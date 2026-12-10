import asyncio
import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Final, Literal, TypeAlias, assert_never
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, JsonValue, TypeAdapter, ValidationError, field_validator

from litellm.litellm_core_utils.url_utils import validate_url
from litellm.proxy.agent_endpoints.agent_writer import (
    AgentDefinition,
    AgentWriter,
    AgentWriterBindingRefusal,
    AgentWriteRefusal,
)
from litellm.proxy.change_requests import (
    AppliedChange,
    PreparedRevision,
    ReviewDecision,
    ReviewedChange,
    StaleReviewedBase,
    Submitter,
    WorkflowDatabase,
    WorkflowTransaction,
)

_AgentName: TypeAlias = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")]
_Limit: TypeAlias = Annotated[int, Field(strict=True, ge=1, le=2_147_483_647)]
_JsonObject: Final = TypeAdapter(dict[str, JsonValue])


class _ProposalModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class PrivateAgentConfig(_ProposalModel):
    name: _AgentName
    url: HttpUrl
    rpm_limit: _Limit | None = None
    tpm_limit: _Limit | None = None
    session_rpm_limit: _Limit | None = None
    session_tpm_limit: _Limit | None = None

    @field_validator("url")
    @classmethod
    def credential_free_destination(cls, url: HttpUrl) -> HttpUrl:
        if url.scheme != "https" or any(
            part is not None for part in (url.username, url.password, url.query, url.fragment)
        ):
            raise ValueError("Use an HTTPS destination without credentials, a query, or a fragment")
        return url

    def agent_definition(self) -> AgentDefinition:
        return AgentDefinition(
            agent_name=self.name,
            agent_card_params={"name": self.name, "url": str(self.url)},
            rpm_limit=self.rpm_limit,
            tpm_limit=self.tpm_limit,
            session_rpm_limit=self.session_rpm_limit,
            session_tpm_limit=self.session_tpm_limit,
        )


class CreatePrivateAgent(_ProposalModel):
    operation: Literal["create"] = "create"
    config: PrivateAgentConfig


class UpdatePrivateAgent(_ProposalModel):
    operation: Literal["update"] = "update"
    agent_id: Annotated[str, Field(min_length=1, max_length=128)]
    config: PrivateAgentConfig


class RetirePrivateAgent(_ProposalModel):
    operation: Literal["retire"] = "retire"
    agent_id: Annotated[str, Field(min_length=1, max_length=128)]


PrivateAgentProposal: TypeAlias = Annotated[
    CreatePrivateAgent | UpdatePrivateAgent | RetirePrivateAgent, Field(discriminator="operation")
]
_Proposal: Final[TypeAdapter[PrivateAgentProposal]] = TypeAdapter(PrivateAgentProposal)


class _ReviewedAgent(_ProposalModel):
    name: _AgentName
    destination_origin: str
    rpm_limit: _Limit | None
    tpm_limit: _Limit | None
    session_rpm_limit: _Limit | None
    session_tpm_limit: _Limit | None

    @classmethod
    def from_config(cls, config: PrivateAgentConfig) -> "_ReviewedAgent":
        host: Final = config.url.host
        port: Final = config.url.port
        return cls(
            name=config.name,
            destination_origin=f"https://{host}" if port == 443 else f"https://{host}:{port}",
            rpm_limit=config.rpm_limit,
            tpm_limit=config.tpm_limit,
            session_rpm_limit=config.session_rpm_limit,
            session_tpm_limit=config.session_tpm_limit,
        )


class PrivateAgentPreview(_ProposalModel):
    before: _ReviewedAgent | None
    after: _ReviewedAgent | None
    destination_changed: bool
    risk: Literal["low", "high"]
    review_reason: Literal["A proxy administrator must review private agent changes"] = (
        "A proxy administrator must review private agent changes"
    )


class _ReviewSnapshot(_ProposalModel):
    preview: PrivateAgentPreview
    base_digest: str | None


class _LiveAgent(_ProposalModel):
    config_version: int
    config: PrivateAgentConfig
    configuration_json: str = Field(repr=False)

    def digest(self) -> str:
        return hashlib.sha256(self.configuration_json.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class AgentPublicationPolicy:
    destinations: frozenset[str]
    reserved_names: frozenset[str] = frozenset()

    def require_allowed(self, config: PrivateAgentConfig) -> None:
        if str(config.url) not in self.destinations or config.name in self.reserved_names:
            raise AgentProposalDenied("The destination or name is not approved for private agents")


@dataclass(frozen=True, slots=True)
class AgentApprovalCheck:
    proposal: PrivateAgentProposal
    policy: AgentPublicationPolicy


class AgentProposalDenied(Exception):
    pass


class AgentBaseUnavailable(Exception):
    pass


_LIVE_AGENT: Final = """
SELECT g.config_version,
       jsonb_build_object('name', a.agent_name, 'url', a.agent_card_params->'url',
                          'rpm_limit', a.rpm_limit, 'tpm_limit', a.tpm_limit,
                          'session_rpm_limit', a.session_rpm_limit, 'session_tpm_limit', a.session_tpm_limit) AS config,
       (to_jsonb(a) - ARRAY['spend','created_at','created_by','updated_at','updated_by'])::text AS configuration_json
FROM "LiteLLM_GovernedAgent" g JOIN "LiteLLM_AgentsTable" a USING (agent_id)
WHERE g.owner_team_id = $1 AND g.agent_id = $2 AND g.retired_at IS NULL AND a.enabled AND NOT a.identity_managed
  AND COALESCE(a.static_headers, '{}'::jsonb) = '{}'::jsonb AND cardinality(a.extra_headers) = 0
  AND COALESCE(a.litellm_params, '{}'::jsonb) = '{}'::jsonb
  AND a.agent_card_params = jsonb_build_object('name', a.agent_name, 'url', a.agent_card_params->'url')
  AND cardinality(a.agent_access_groups) = 0 AND cardinality(a.access_group_ids) = 0
  AND a.object_permission_id IS NULL AND a.kill_switch IS NULL AND a.execution_mode = 'autonomous'
"""

_INSERT_GRANT: Final = """
INSERT INTO "LiteLLM_GovernedAgent" (agent_id, owner_team_id, config_version) VALUES ($1, $2, 1)
"""

_ADVANCE_VERSION: Final = """
UPDATE "LiteLLM_GovernedAgent"
SET config_version = config_version + 1, retired_at = CASE WHEN $3::boolean THEN CURRENT_TIMESTAMP END
WHERE agent_id = $1 AND config_version = $2
"""

_LOCK_TEAM: Final = """
SELECT blocked, members_with_roles FROM "LiteLLM_TeamTable" WHERE team_id = $1 FOR SHARE
"""
_LOCK_KEY: Final = """
SELECT key_id FROM "LiteLLM_VerificationToken"
WHERE key_id = $1 AND team_id = $2 AND user_id IS NULL AND agent_id IS NULL AND project_id IS NULL
  AND blocked IS NOT TRUE AND (expires IS NULL OR expires > clock_timestamp())
FOR SHARE
"""
_LOCK_REVIEWER: Final = """
SELECT user_id FROM "LiteLLM_UserTable" WHERE user_id = $1 AND user_role = 'proxy_admin' FOR SHARE
"""
_LOCK_AUTHOR: Final = """
SELECT user_id FROM "LiteLLM_UserTable" WHERE user_id = $1 FOR SHARE
"""


class _Member(BaseModel):
    model_config = ConfigDict(frozen=True)
    user_id: str | None = None


_Roster: Final = TypeAdapter(tuple[_Member, ...])


async def require_agent_submitter(tx: WorkflowTransaction, team_id: str, actor: Submitter) -> None:
    team: Final = await tx.query_raw(_LOCK_TEAM, team_id)
    if not team or team[0]["blocked"] is not False:
        raise AgentProposalDenied("The team is not available")
    if actor.kind == "key":
        if not await tx.query_raw(_LOCK_KEY, actor.id, team_id):
            raise AgentProposalDenied("The team key no longer has access")
        return
    raw_roster: Final = team[0]["members_with_roles"]
    try:
        roster: Final = () if raw_roster == {} else _Roster.validate_python(raw_roster)
    except ValidationError:
        raise AgentProposalDenied("The team's membership could not be verified") from None
    if not any(member.user_id == actor.id for member in roster) or not await tx.query_raw(_LOCK_AUTHOR, actor.id):
        raise AgentProposalDenied("The author no longer belongs to the team")


async def require_agent_reviewer(tx: WorkflowTransaction, user_id: str) -> None:
    if not await tx.query_raw(_LOCK_REVIEWER, user_id):
        raise AgentProposalDenied("A current proxy administrator must review private agent changes")


async def _live_agent(tx: WorkflowTransaction, team_id: str, agent_id: str, *, for_update: bool) -> _LiveAgent | None:
    rows: Final = await tx.query_raw(
        _LIVE_AGENT + " FOR UPDATE OF g, a" if for_update else _LIVE_AGENT, team_id, agent_id
    )
    if not rows:
        return None
    try:
        return _LiveAgent.model_validate(rows[0])
    except ValidationError:
        return None


class PrivateAgentChanges:
    """Prepare and apply private proposals; the workflow owns commits, revisions, and events."""

    def __init__(self, database: WorkflowDatabase, policy: Callable[[], AgentPublicationPolicy]) -> None:
        self._database = database
        self._policy = policy

    async def prepare(
        self,
        team_id: str,
        actor: Submitter,
        proposal: PrivateAgentProposal,
        *,
        revising: PreparedRevision | None = None,
    ) -> tuple[PreparedRevision, PrivateAgentPreview]:
        """Build a review snapshot of an eligible target without changing serving state."""
        policy: Final = self._policy()
        async with self._database.tx() as tx:
            await require_agent_submitter(tx, team_id, actor)
            live: Final = (
                None
                if isinstance(proposal, CreatePrivateAgent)
                else await _live_agent(tx, team_id, proposal.agent_id, for_update=False)
            )
            if not isinstance(proposal, CreatePrivateAgent) and live is None:
                raise AgentBaseUnavailable("The target is not a live private agent of this team")
        base_version: Final = live.config_version if live is not None else None
        base_digest: Final = live.digest() if live is not None else None
        if revising is not None:
            reviewed: Final = _ReviewSnapshot.model_validate(revising.review_snapshot)
            if (base_version, base_digest) != (revising.base_version, reviewed.base_digest):
                raise AgentBaseUnavailable("The reviewed agent changed")
        after: Final = None if isinstance(proposal, RetirePrivateAgent) else proposal.config
        if after is not None:
            policy.require_allowed(after)
        before: Final = live.config if live is not None and str(live.config.url) in policy.destinations else None
        destination_changed: Final = (live.config.url if live is not None else None) != (
            after.url if after is not None else None
        )
        preview: Final = PrivateAgentPreview(
            before=_ReviewedAgent.from_config(before) if before is not None else None,
            after=_ReviewedAgent.from_config(after) if after is not None else None,
            destination_changed=destination_changed,
            risk="low"
            if before is not None and after is not None and (before.name, before.url) == (after.name, after.url)
            else "high",
        )
        snapshot: Final = _ReviewSnapshot(preview=preview, base_digest=base_digest)
        return (
            PreparedRevision(
                base_version=base_version,
                proposal=_JsonObject.validate_python(proposal.model_dump(mode="json")),
                review_snapshot=_JsonObject.validate_python(snapshot.model_dump(mode="json")),
            ),
            preview,
        )

    async def check_approval(self, change: ReviewedChange) -> AgentApprovalCheck:
        """Validate the reviewed destination outside the write transaction, with a bounded wait."""
        proposal: Final = _Proposal.validate_python(change.revision.proposal)
        policy: Final = self._policy()
        if not isinstance(proposal, RetirePrivateAgent):
            policy.require_allowed(proposal.config)
            try:
                await asyncio.wait_for(asyncio.to_thread(validate_url, str(proposal.config.url)), timeout=3)
            except (ValueError, TimeoutError):
                raise AgentProposalDenied("The destination did not pass approval checks") from None
        return AgentApprovalCheck(proposal, policy)

    async def apply(
        self, tx: WorkflowTransaction, change: ReviewedChange, decision: ReviewDecision, check: AgentApprovalCheck
    ) -> AppliedChange | StaleReviewedBase:
        """Apply only the checked revision in the workflow transaction."""
        from prisma import Prisma

        if not isinstance(tx, Prisma):
            raise TypeError("Private agent changes require a Prisma transaction")
        writer: Final = AgentWriter.bind(tx, actor_id=decision.user_id)
        if isinstance(writer, AgentWriterBindingRefusal):
            raise TypeError("Private agent changes require an active transaction and an audit actor")
        proposal: Final = _Proposal.validate_python(change.revision.proposal)
        if (change.resource_type, change.operation) != ("agent", proposal.operation):
            raise AgentProposalDenied("The reviewed operation does not match the proposal")
        if (proposal, self._policy()) != (check.proposal, check.policy):
            raise AgentProposalDenied("The reviewed proposal or publication policy changed")
        await require_agent_submitter(tx, change.team_id, Submitter(kind=change.submitter_kind, id=change.submitter_id))
        await require_agent_reviewer(tx, decision.user_id)
        if change.submitter_kind == "user" and change.submitter_id == decision.user_id:
            raise AgentProposalDenied("A submitter cannot approve their own request")
        match proposal:
            case CreatePrivateAgent(config=config):
                if change.resource_id is not None or change.revision.base_version is not None:
                    raise AgentProposalDenied("A new agent cannot replace an existing target")
                write: Final = await writer.create(str(uuid4()), config.agent_definition())
                if write is AgentWriteRefusal.NAME_CONFLICT:
                    return StaleReviewedBase()
                if isinstance(write, AgentWriteRefusal):
                    raise TypeError("Agent writer refused a validated create")
                await tx.execute_raw(_INSERT_GRANT, write.agent_id, change.team_id)
                return AppliedChange(resource_id=write.agent_id, audit_id=write.audit_id)
            case UpdatePrivateAgent() | RetirePrivateAgent():
                return await self._update(tx, writer, change, proposal)
            case _:
                assert_never(proposal)

    async def _update(
        self,
        tx: WorkflowTransaction,
        writer: AgentWriter,
        change: ReviewedChange,
        proposal: UpdatePrivateAgent | RetirePrivateAgent,
    ) -> AppliedChange | StaleReviewedBase:
        if change.resource_id != proposal.agent_id:
            raise AgentProposalDenied("The reviewed agent does not match the target")
        snapshot: Final = _ReviewSnapshot.model_validate(change.revision.review_snapshot)
        live: Final = await _live_agent(tx, change.team_id, proposal.agent_id, for_update=True)
        if live is None or (live.config_version, live.digest()) != (change.revision.base_version, snapshot.base_digest):
            return StaleReviewedBase()
        retiring: Final = isinstance(proposal, RetirePrivateAgent)
        write: Final = (
            await writer.replace(proposal.agent_id, proposal.config.agent_definition())
            if isinstance(proposal, UpdatePrivateAgent)
            else await writer.retire(proposal.agent_id)
        )
        if write is AgentWriteRefusal.NAME_CONFLICT:
            return StaleReviewedBase()
        if isinstance(write, AgentWriteRefusal):
            raise TypeError("Agent writer refused a locked, validated update")
        if await tx.execute_raw(_ADVANCE_VERSION, proposal.agent_id, live.config_version, retiring) != 1:
            return StaleReviewedBase()
        return AppliedChange(resource_id=write.agent_id, audit_id=write.audit_id)
