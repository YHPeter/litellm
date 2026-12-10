from collections.abc import Callable, Coroutine
from typing import Annotated, Final, NamedTuple, TypeAlias
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter
from typing_extensions import override

from litellm.proxy.agent_endpoints.private_agent_changes import (
    AgentBaseUnavailable,
    AgentProposalDenied,
    AgentPublicationPolicy,
    CreatePrivateAgent,
    PrivateAgentChanges,
    PrivateAgentPreview,
    PrivateAgentProposal,
    require_agent_reviewer,
    require_agent_submitter,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.change_requests import (
    AppliedChange,
    AuthorizeChange,
    ChangeRequestWorkflow,
    RequestRef,
    RequestScope,
    RequestView,
    ReviewDecision,
    ReviewedChange,
    StaleReviewedBase,
    Submission,
    SubmissionScope,
    Submitter,
    WorkflowConflict,
    WorkflowDatabase,
    WorkflowResult,
    WorkflowState,
    WorkflowTransaction,
)
from litellm.proxy.deps.database import DatabaseDep
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles

_RESOURCE: Final = "agent"
_JsonObject: Final = TypeAdapter(dict[str, JsonValue])
_KEY_SUBMITTER: Final = """
SELECT key_id FROM "LiteLLM_VerificationToken"
WHERE token = $1 AND team_id = $2 AND user_id IS NULL AND agent_id IS NULL AND project_id IS NULL
"""
if not callable(user_api_key_auth):
    raise TypeError("Proxy authentication dependency is not callable")
_Identity: TypeAlias = Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]
_Team: TypeAlias = Annotated[str | None, Query(min_length=1, max_length=128)]
_Revision: TypeAlias = Annotated[int, Field(strict=True, ge=1, le=2_147_483_647)]
_Limit: TypeAlias = Annotated[int, Query(ge=1, le=100)]


class _Services(NamedTuple):
    workflow: ChangeRequestWorkflow
    changes: PrivateAgentChanges
    database: WorkflowDatabase


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class ProposalBody(_Body):
    proposal: PrivateAgentProposal


class ReviseBody(ProposalBody):
    revision: _Revision


class DecisionBody(_Body):
    revision: _Revision
    note: Annotated[str, Field(max_length=1_000)] | None = None


class AgentRequest(WorkflowState):
    team_id: str
    agent_id: str | None
    operation: str
    preview: PrivateAgentPreview


class AgentRequestPage(_Body):
    items: tuple[AgentRequest, ...]
    next_cursor: UUID | None


class _SafeRoute(APIRoute):
    @override
    def get_route_handler(self) -> Callable[[Request], Coroutine[object, object, Response]]:
        handle: Final = super().get_route_handler()

        async def handler(request: Request) -> Response:
            try:
                return await handle(request)
            except RequestValidationError:
                raise HTTPException(422, "Invalid private agent request") from None
            except AgentProposalDenied:
                raise HTTPException(403, "The caller or proposal is not allowed") from None
            except AgentBaseUnavailable:
                raise _review_conflict() from None

        return handler


def _target(proposal: PrivateAgentProposal) -> str | None:
    return None if isinstance(proposal, CreatePrivateAgent) else proposal.agent_id


async def _as_author(auth: UserAPIKeyAuth, team_id: str | None, database: WorkflowDatabase) -> tuple[str, Submitter]:
    if not auth.team_id or (team_id is not None and team_id != auth.team_id):
        raise AgentProposalDenied("A team-scoped identity is required")
    if auth.agent_id or auth.project_id:
        raise AgentProposalDenied("A team-scoped identity is required")
    if auth.user_id:
        return auth.team_id, Submitter(kind="user", id=auth.user_id)
    if auth.via_virtual_key and auth.token:
        async with database.tx() as tx:
            rows: Final = await tx.query_raw(_KEY_SUBMITTER, auth.token, auth.team_id)
            key_id: Final = rows[0]["key_id"] if rows else None
            if isinstance(key_id, str) and key_id:
                return auth.team_id, Submitter(kind="key", id=key_id)
    raise AgentProposalDenied("A stable submitter identity is required")


def _author_scope(team_id: str, actor: Submitter) -> tuple[RequestScope, AuthorizeChange]:
    async def authorize(tx: WorkflowTransaction) -> None:
        await require_agent_submitter(tx, team_id, actor)

    return RequestScope(team_id=team_id, owner=actor, resource_type=_RESOURCE), authorize


def _review_scope(auth: UserAPIKeyAuth, team_id: str | None) -> tuple[RequestScope, ReviewDecision, AuthorizeChange]:
    resolved_team: Final = team_id or auth.team_id
    if auth.user_role != LitellmUserRoles.PROXY_ADMIN or not auth.user_id:
        raise AgentProposalDenied("A proxy administrator is required")
    if not resolved_team or auth.team_id not in (None, resolved_team):
        raise AgentProposalDenied("A team in the reviewer's scope is required")
    if auth.agent_id or auth.project_id:
        raise AgentProposalDenied("A scoped agent or project key cannot review")
    decision: Final = ReviewDecision(user_id=auth.user_id)

    async def authorize(tx: WorkflowTransaction) -> None:
        await require_agent_reviewer(tx, decision.user_id)

    return RequestScope(team_id=resolved_team, owner=None, resource_type=_RESOURCE), decision, authorize


async def _read_scope(
    auth: UserAPIKeyAuth, team_id: str | None, database: WorkflowDatabase
) -> tuple[RequestScope, AuthorizeChange]:
    if auth.user_role == LitellmUserRoles.PROXY_ADMIN:
        scope, _, authorize = _review_scope(auth, team_id)
        return scope, authorize
    return _author_scope(*await _as_author(auth, team_id, database))


def _public_view(view: RequestView) -> AgentRequest:
    return AgentRequest(
        request_id=view.request_id,
        status=view.status,
        current_revision=view.current_revision,
        decided_by=view.decided_by if view.status != "withdrawn" else None,
        decision_note=view.decision_note,
        team_id=view.change.team_id,
        operation=view.change.operation,
        agent_id=view.change.resource_id,
        preview=PrivateAgentPreview.model_validate(view.change.revision.review_snapshot["preview"]),
    )


async def _read(
    workflow: ChangeRequestWorkflow, scope: RequestScope, authorize: AuthorizeChange, request_id: UUID
) -> RequestView:
    view: Final = await workflow.read_view(scope, request_id, authorize=authorize)
    if view is None:
        raise HTTPException(404, "Private agent request not found")
    return view


def _expected(view: RequestView, revision: int) -> RequestRef:
    if view.current_revision != revision:
        raise _review_conflict()
    return RequestRef(team_id=view.change.team_id, request_id=view.request_id, revision=revision)


async def _submit_new_or_replay(
    service: _Services,
    scope: SubmissionScope,
    proposal: PrivateAgentProposal,
    authorize: AuthorizeChange,
) -> WorkflowState:
    workflow, changes, _ = service
    payload: Final = _JsonObject.validate_python(proposal.model_dump(mode="json"))
    replay: Final = await workflow.replay(scope, payload, authorize=authorize)
    if replay is not None:
        return _mutation_view(replay)
    try:
        revision, _ = await changes.prepare(scope.team_id, scope.actor, proposal)
    except (AgentBaseUnavailable, AgentProposalDenied):
        raced_replay: Final = await workflow.replay(scope, payload, authorize=authorize)
        if raced_replay is None:
            raise
        return _mutation_view(raced_replay)
    submission: Final = Submission(
        team_id=scope.team_id,
        actor=scope.actor,
        idempotency_key=scope.idempotency_key,
        resource_type=scope.resource_type,
        resource_id=scope.resource_id,
        operation=scope.operation,
        revision=revision,
    )
    return _mutation_view(await workflow.submit(submission, authorize=authorize))


def build_agent_request_router(policy: Callable[[], AgentPublicationPolicy]) -> APIRouter:
    """Build the private agent API without registering it on the shipping proxy."""
    router: Final = APIRouter(prefix="/v1/change_requests", route_class=_SafeRoute, include_in_schema=False)

    async def services(database: DatabaseDep) -> _Services:
        if database is None:
            raise HTTPException(503, "Change requests are unavailable")
        db: Final = database.prisma
        return _Services(ChangeRequestWorkflow(db), PrivateAgentChanges(db, policy), db)

    async def preview(
        body: ProposalBody,
        auth: _Identity,
        service: Annotated[_Services, Depends(services)],
        team_id: _Team = None,
    ) -> PrivateAgentPreview:
        team, actor = await _as_author(auth, team_id, service.database)
        _, preview = await service.changes.prepare(team, actor, body.proposal)
        return preview

    async def submit(
        body: ProposalBody,
        auth: _Identity,
        idempotency_key: Annotated[str, Header(min_length=1, max_length=128)],
        service: Annotated[_Services, Depends(services)],
        team_id: _Team = None,
    ) -> WorkflowState:
        team, actor = await _as_author(auth, team_id, service.database)
        _, authorize = _author_scope(team, actor)
        scope: Final = SubmissionScope(
            team_id=team,
            actor=actor,
            idempotency_key=idempotency_key,
            resource_type=_RESOURCE,
            resource_id=_target(body.proposal),
            operation=body.proposal.operation,
        )
        return await _submit_new_or_replay(service, scope, body.proposal, authorize)

    async def list_requests(
        auth: _Identity,
        service: Annotated[_Services, Depends(services)],
        team_id: _Team = None,
        after: UUID | None = None,
        limit: _Limit = 50,
    ) -> AgentRequestPage:
        scope, authorize = await _read_scope(auth, team_id, service.database)
        views: Final = await service.workflow.list_views(scope, after=after, limit=limit + 1, authorize=authorize)
        return AgentRequestPage(
            items=tuple(_public_view(view) for view in views[:limit]),
            next_cursor=views[limit - 1].request_id if len(views) > limit else None,
        )

    async def read(
        request_id: UUID,
        auth: _Identity,
        service: Annotated[_Services, Depends(services)],
        team_id: _Team = None,
    ) -> AgentRequest:
        scope, authorize = await _read_scope(auth, team_id, service.database)
        return _public_view(await _read(service.workflow, scope, authorize, request_id))

    async def revise(
        request_id: UUID,
        body: ReviseBody,
        auth: _Identity,
        service: Annotated[_Services, Depends(services)],
        team_id: _Team = None,
    ) -> WorkflowState:
        workflow, changes, db = service
        team, actor = await _as_author(auth, team_id, db)
        scope, authorize = _author_scope(team, actor)
        view: Final = await _read(workflow, scope, authorize, request_id)
        request: Final = _expected(view, body.revision)
        if (body.proposal.operation, _target(body.proposal)) != (view.change.operation, view.change.resource_id):
            raise _review_conflict()
        revision, _ = await changes.prepare(team, actor, body.proposal, revising=view.change.revision)
        return _mutation_view(await workflow.revise(request, actor, revision, authorize=authorize))

    async def withdraw(
        request_id: UUID,
        body: DecisionBody,
        auth: _Identity,
        service: Annotated[_Services, Depends(services)],
        team_id: _Team = None,
    ) -> WorkflowState:
        workflow, _, db = service
        team, actor = await _as_author(auth, team_id, db)
        scope, authorize = _author_scope(team, actor)
        view: Final = await _read(workflow, scope, authorize, request_id)
        return _mutation_view(
            await workflow.withdraw(_expected(view, body.revision), actor, body.note, authorize=authorize)
        )

    async def reject(
        request_id: UUID,
        body: DecisionBody,
        auth: _Identity,
        service: Annotated[_Services, Depends(services)],
        team_id: _Team = None,
    ) -> WorkflowState:
        scope, reviewer, authorize = _review_scope(auth, team_id)
        view: Final = await _read(service.workflow, scope, authorize, request_id)
        decision: Final = ReviewDecision(user_id=reviewer.user_id, note=body.note)
        return _mutation_view(
            await service.workflow.reject(_expected(view, body.revision), decision, authorize=authorize)
        )

    async def approve(
        request_id: UUID,
        body: DecisionBody,
        auth: _Identity,
        service: Annotated[_Services, Depends(services)],
        team_id: _Team = None,
    ) -> WorkflowState:
        workflow, changes, _ = service
        scope, reviewer, authorize = _review_scope(auth, team_id)
        view: Final = await _read(workflow, scope, authorize, request_id)
        request: Final = _expected(view, body.revision)
        decision: Final = ReviewDecision(user_id=reviewer.user_id, note=body.note)
        if view.status != "pending" or (
            view.change.submitter_kind == "user" and view.change.submitter_id == decision.user_id
        ):
            raise _review_conflict()
        check: Final = await changes.check_approval(view.change)

        async def apply(tx: WorkflowTransaction, change: ReviewedChange) -> AppliedChange | StaleReviewedBase:
            return await changes.apply(tx, change, decision, check)

        state: Final = _mutation_view(await workflow.approve(request, decision, apply))
        if state.status == "stale":
            raise _review_conflict()
        return state

    router.add_api_route("/preview", preview, methods=["POST"])
    router.add_api_route("", submit, methods=["POST"])
    router.add_api_route("", list_requests, methods=["GET"])
    router.add_api_route("/{request_id}", read, methods=["GET"])
    router.add_api_route("/{request_id}/revise", revise, methods=["POST"])
    router.add_api_route("/{request_id}/withdraw", withdraw, methods=["POST"])
    router.add_api_route("/{request_id}/reject", reject, methods=["POST"])
    router.add_api_route("/{request_id}/approve", approve, methods=["POST"])
    return router


def _review_conflict() -> HTTPException:
    return HTTPException(409, "The request or reviewed agent changed; read it again")


def _mutation_view(state: WorkflowResult) -> WorkflowState:
    if isinstance(state, WorkflowConflict):
        raise _review_conflict()
    return state.model_copy(update={"decided_by": None}) if state.status == "withdrawn" else state
