import asyncio
import os
import sys
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

import psycopg
import pytest
import pytest_asyncio
from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma
from psycopg import sql
from pydantic import HttpUrl, ValidationError
from typing_extensions import LiteralString

from litellm.proxy.agent_endpoints.private_agent_changes import (
    AgentBaseUnavailable,
    AgentProposalDenied,
    AgentPublicationPolicy,
    CreatePrivateAgent,
    PrivateAgentChanges,
    PrivateAgentConfig,
    PrivateAgentProposal,
    RetirePrivateAgent,
    UpdatePrivateAgent,
)
from litellm.proxy.change_requests import (
    AppliedChange,
    ChangeRequestWorkflow,
    RequestRef,
    ReviewDecision,
    ReviewedChange,
    StaleReviewedBase,
    Submission,
    Submitter,
    WorkflowState,
    WorkflowTransaction,
)
from tests.integration._support.database import read_rows, scratch_database, write_rows
from tests.integration._support.prisma_clients import connected_proxy_prisma

_TEAM: Final = "private-team"
_AUTHOR: Final = Submitter(kind="user", id="proposal-author")
_DECISION: Final = ReviewDecision(user_id="proposal-reviewer", note="Reviewed")
_DESTINATION: Final = HttpUrl("https://1.1.1.1/a2a")

pytestmark = pytest.mark.asyncio(loop_scope="module")


@pytest.fixture(scope="module")
def agent_proposal_db() -> Iterator[str]:
    root: Final = Path(__file__).resolve().parents[3]
    schema: Final = root / "litellm/proxy/schema.prisma"
    stage: Final = root / "tests/integration/database/migrations/change_requests/stage.sql"
    with scratch_database("private_agent_changes") as url:
        run_prisma(
            (sys.executable, "-I", "-m", "prisma", "db", "push", "--skip-generate", "--schema", str(schema)),
            env={**os.environ, "DATABASE_URL": url},
            timeout=prisma_migrate_deploy_timeout(),
        )
        with psycopg.connect(url) as db:
            db.execute(cast(LiteralString, stage.read_text()))  # cast-ok: Git-tracked, static SQL fixture
            db.execute(
                'INSERT INTO "LiteLLM_TeamTable" (team_id, members_with_roles) VALUES (%s, %s::jsonb)',
                (_TEAM, '[{"user_id":"proposal-author","role":"user"}]'),
            )
            db.execute(
                'INSERT INTO "LiteLLM_UserTable" (user_id, user_role) VALUES (%s, %s), (%s, %s)',
                (_AUTHOR.id, "internal_user", _DECISION.user_id, "proxy_admin"),
            )
        yield url


@dataclass(frozen=True, slots=True)
class _AgentProposals:
    workflow: ChangeRequestWorkflow
    changes: PrivateAgentChanges

    async def submit(self, key: str, proposed: PrivateAgentProposal) -> tuple[RequestRef, ReviewedChange]:
        prepared, _ = await self.changes.prepare(_TEAM, _AUTHOR, proposed)
        resource_id: Final = None if isinstance(proposed, CreatePrivateAgent) else proposed.agent_id
        state: Final = await self.workflow.submit(
            Submission(
                team_id=_TEAM,
                actor=_AUTHOR,
                idempotency_key=key,
                resource_type="agent",
                resource_id=resource_id,
                operation=proposed.operation,
                revision=prepared,
            )
        )
        assert isinstance(state, WorkflowState), state
        return RequestRef(team_id=_TEAM, request_id=state.request_id, revision=1), ReviewedChange(
            team_id=_TEAM,
            submitter_kind=_AUTHOR.kind,
            submitter_id=_AUTHOR.id,
            resource_type="agent",
            resource_id=resource_id,
            operation=proposed.operation,
            revision=prepared,
        )

    async def approve(self, request: RequestRef, review: ReviewedChange) -> WorkflowState:
        check: Final = await self.changes.check_approval(review)

        async def apply(tx: WorkflowTransaction, locked: ReviewedChange) -> AppliedChange | StaleReviewedBase:
            return await self.changes.apply(tx, locked, _DECISION, check)

        state: Final = await self.workflow.approve(request, _DECISION, apply)
        assert isinstance(state, WorkflowState), state
        return state


@pytest_asyncio.fixture(loop_scope="module")
async def agent_proposals(agent_proposal_db: str, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_AgentProposals]:
    monkeypatch.setenv("DATABASE_URL", agent_proposal_db)
    monkeypatch.delenv("DATABASE_URL_READ_REPLICA", raising=False)
    async with connected_proxy_prisma(agent_proposal_db) as database:
        await database.health_check()
        yield _AgentProposals(
            ChangeRequestWorkflow(database),
            PrivateAgentChanges(
                database, lambda: AgentPublicationPolicy(frozenset({str(_DESTINATION), "https://127.0.0.1/a2a"}))
            ),
        )


_PUBLICATION: Final = """
SELECT a.agent_id, a.rpm_limit, a.enabled, g.owner_team_id, g.config_version, g.retired_at IS NOT NULL AS retired
FROM "LiteLLM_AgentsTable" a JOIN "LiteLLM_GovernedAgent" g USING (agent_id)
WHERE a.agent_name = %s
"""


async def test_unreadable_team_membership_refuses_a_proposal(
    agent_proposals: _AgentProposals, agent_proposal_db: str
) -> None:
    team: Final = "unreadable-roster"
    write_rows(
        'INSERT INTO "LiteLLM_TeamTable" (team_id, members_with_roles) VALUES (%s, %s::jsonb)',
        (team, '[{"user_id":false}]'),
        database_url=agent_proposal_db,
    )
    config: Final = PrivateAgentConfig(name="unreadable-roster", url=_DESTINATION)
    with pytest.raises(AgentProposalDenied, match="membership could not be verified"):
        await agent_proposals.changes.prepare(team, _AUTHOR, CreatePrivateAgent(config=config))


async def test_pending_update_and_retirement_only_change_the_agent_on_approval(
    agent_proposals: _AgentProposals, agent_proposal_db: str
) -> None:
    config: Final = PrivateAgentConfig(name="private-lifecycle", url=_DESTINATION, rpm_limit=12)
    create, create_review = await agent_proposals.submit("lifecycle-create", CreatePrivateAgent(config=config))
    assert create_review.revision.review_snapshot["preview"] == {
        "before": None,
        "after": {
            "name": config.name,
            "destination_origin": "https://1.1.1.1",
            "rpm_limit": 12,
            "tpm_limit": None,
            "session_rpm_limit": None,
            "session_tpm_limit": None,
        },
        "destination_changed": True,
        "risk": "high",
        "review_reason": "A proxy administrator must review private agent changes",
    }
    assert read_rows(_PUBLICATION, (config.name,), database_url=agent_proposal_db) == []
    assert (await agent_proposals.approve(create, create_review)).status == "applied"
    initial: Final = read_rows(_PUBLICATION, (config.name,), database_url=agent_proposal_db)
    agent_id: Final = initial[0]["agent_id"]
    assert isinstance(agent_id, str)
    assert initial == [
        {
            "agent_id": agent_id,
            "rpm_limit": 12,
            "enabled": True,
            "owner_team_id": _TEAM,
            "config_version": 1,
            "retired": False,
        }
    ]

    edited: Final = PrivateAgentConfig(name=config.name, url=_DESTINATION, rpm_limit=24)
    update, update_review = await agent_proposals.submit(
        "lifecycle-update", UpdatePrivateAgent(agent_id=agent_id, config=edited)
    )
    assert read_rows(_PUBLICATION, (config.name,), database_url=agent_proposal_db) == initial
    assert (await agent_proposals.approve(update, update_review)).status == "applied"
    after_edit: Final = [{**initial[0], "rpm_limit": 24, "config_version": 2}]
    assert read_rows(_PUBLICATION, (config.name,), database_url=agent_proposal_db) == after_edit

    retire, retire_review = await agent_proposals.submit("lifecycle-retire", RetirePrivateAgent(agent_id=agent_id))
    assert read_rows(_PUBLICATION, (config.name,), database_url=agent_proposal_db) == after_edit
    assert (await agent_proposals.approve(retire, retire_review)).status == "applied"
    assert read_rows(_PUBLICATION, (config.name,), database_url=agent_proposal_db) == [
        {**after_edit[0], "enabled": False, "config_version": 3, "retired": True}
    ]
    assert read_rows(
        'SELECT action, changed_by, (updated_values::text LIKE %s) AS has_url FROM "LiteLLM_AuditLog" '
        "WHERE object_id = %s ORDER BY CASE action WHEN 'create' THEN 0 WHEN 'update' THEN 1 ELSE 2 END",
        ("%https://%", agent_id),
        database_url=agent_proposal_db,
    ) == [
        {"action": action, "changed_by": _DECISION.user_id, "has_url": False}
        for action in ("create", "update", "delete")
    ]


async def test_direct_edit_makes_the_review_stale_without_overwriting_the_agent(
    agent_proposals: _AgentProposals, agent_proposal_db: str
) -> None:
    config: Final = PrivateAgentConfig(name="direct-edit", url=_DESTINATION, rpm_limit=12)
    create, create_review = await agent_proposals.submit("direct-create", CreatePrivateAgent(config=config))
    assert (await agent_proposals.approve(create, create_review)).status == "applied"
    agent_id: Final = read_rows(_PUBLICATION, (config.name,), database_url=agent_proposal_db)[0]["agent_id"]
    assert isinstance(agent_id, str)
    proposal: Final = UpdatePrivateAgent(agent_id=agent_id, config=config)
    update, review = await agent_proposals.submit("direct-conflict", proposal)
    prepared, _ = await agent_proposals.changes.prepare(_TEAM, _AUTHOR, proposal, revising=review.revision)
    assert prepared == review.revision
    write_rows(
        'UPDATE "LiteLLM_AgentsTable" SET rpm_limit = 55 WHERE agent_id = %s',
        (agent_id,),
        database_url=agent_proposal_db,
    )
    with pytest.raises(AgentBaseUnavailable, match="reviewed agent changed"):
        await agent_proposals.changes.prepare(_TEAM, _AUTHOR, proposal, revising=review.revision)
    assert (await agent_proposals.approve(update, review)).status == "stale"
    assert read_rows(_PUBLICATION, (config.name,), database_url=agent_proposal_db) == [
        {
            "agent_id": agent_id,
            "rpm_limit": 55,
            "enabled": True,
            "owner_team_id": _TEAM,
            "config_version": 1,
            "retired": False,
        }
    ]


async def test_competing_creates_leave_one_live_agent_grant_and_approval(
    agent_proposals: _AgentProposals, agent_proposal_db: str
) -> None:
    proposal: Final = CreatePrivateAgent(config=PrivateAgentConfig(name="competing-create", url=_DESTINATION))
    first, first_review = await agent_proposals.submit("competing-first", proposal)
    second, second_review = await agent_proposals.submit("competing-second", proposal)
    outcomes: Final = await asyncio.gather(
        agent_proposals.approve(first, first_review), agent_proposals.approve(second, second_review)
    )
    assert sorted(state.status for state in outcomes) == ["applied", "stale"]
    assert len(read_rows(_PUBLICATION, (proposal.config.name,), database_url=agent_proposal_db)) == 1
    assert read_rows(
        """SELECT event_type, count(*)::int AS events FROM "LiteLLM_ChangeRequestOutbox"
           WHERE request_id IN (%s::uuid, %s::uuid) GROUP BY event_type ORDER BY event_type""",
        (str(first.request_id), str(second.request_id)),
        database_url=agent_proposal_db,
    ) == [{"event_type": "applied", "events": 1}, {"event_type": "submitted", "events": 2}]


async def test_reviewed_rename_collision_keeps_original_configuration_and_audit(
    agent_proposals: _AgentProposals, agent_proposal_db: str
) -> None:
    original: Final = PrivateAgentConfig(name="rename-original", url=_DESTINATION, rpm_limit=10)
    occupied: Final = PrivateAgentConfig(name="rename-occupied", url=_DESTINATION, rpm_limit=20)
    create, review = await agent_proposals.submit("rename-original", CreatePrivateAgent(config=original))
    assert (await agent_proposals.approve(create, review)).status == "applied"
    before: Final = read_rows(_PUBLICATION, (original.name,), database_url=agent_proposal_db)
    agent_id: Final = before[0]["agent_id"]
    assert isinstance(agent_id, str)
    rename, rename_review = await agent_proposals.submit(
        "rename-collision", UpdatePrivateAgent(agent_id=agent_id, config=occupied)
    )
    other, other_review = await agent_proposals.submit("rename-occupied", CreatePrivateAgent(config=occupied))
    assert (await agent_proposals.approve(other, other_review)).status == "applied"

    assert (await agent_proposals.approve(rename, rename_review)).status == "stale"
    assert read_rows(_PUBLICATION, (original.name,), database_url=agent_proposal_db) == before
    assert read_rows(
        'SELECT action FROM "LiteLLM_AuditLog" WHERE object_id = %s', (agent_id,), database_url=agent_proposal_db
    ) == [{"action": "create"}]
    assert read_rows(
        'SELECT event_type FROM "LiteLLM_ChangeRequestOutbox" WHERE request_id = %s::uuid',
        (str(rename.request_id),),
        database_url=agent_proposal_db,
    ) == [{"event_type": "submitted"}]


async def test_reviewer_demotion_leaves_the_request_pending_and_no_live_agent(
    agent_proposals: _AgentProposals, agent_proposal_db: str
) -> None:
    proposal: Final = CreatePrivateAgent(config=PrivateAgentConfig(name="demoted-reviewer", url=_DESTINATION))
    request, change = await agent_proposals.submit("demoted-create", proposal)
    try:
        write_rows(
            'UPDATE "LiteLLM_UserTable" SET user_role = %s WHERE user_id = %s',
            ("internal_user", _DECISION.user_id),
            database_url=agent_proposal_db,
        )
        with pytest.raises(AgentProposalDenied, match="current proxy administrator"):
            await agent_proposals.approve(request, change)
    finally:
        write_rows(
            'UPDATE "LiteLLM_UserTable" SET user_role = %s WHERE user_id = %s',
            ("proxy_admin", _DECISION.user_id),
            database_url=agent_proposal_db,
        )
    assert await agent_proposals.workflow.read(_TEAM, request.request_id) == WorkflowState(
        request_id=request.request_id, current_revision=1, status="pending"
    )
    assert read_rows(_PUBLICATION, (proposal.config.name,), database_url=agent_proposal_db) == []


async def test_destination_checks_fail_closed_and_keep_the_agent_unpublished(
    agent_proposals: _AgentProposals, agent_proposal_db: str
) -> None:
    proposal: Final = CreatePrivateAgent(
        config=PrivateAgentConfig(name="internal-target", url=HttpUrl("https://127.0.0.1/a2a"))
    )
    request, change = await agent_proposals.submit("internal-target", proposal)
    with pytest.raises(AgentProposalDenied, match="did not pass approval checks"):
        await agent_proposals.approve(request, change)
    assert await agent_proposals.workflow.read(_TEAM, request.request_id) == WorkflowState(
        request_id=request.request_id, current_revision=1, status="pending"
    )
    assert read_rows(_PUBLICATION, (proposal.config.name,), database_url=agent_proposal_db) == []
    with pytest.raises(ValidationError, match="without credentials, a query, or a fragment"):
        PrivateAgentConfig(name="credential-url", url=HttpUrl("https://1.1.1.1/?token=private-marker"))


@pytest.mark.parametrize(
    ("step", "table", "condition"),
    [
        ("audit", "LiteLLM_AuditLog", "FALSE"),
        ("grant", "LiteLLM_GovernedAgent", "FALSE"),
        ("decision", "LiteLLM_ChangeRequest", "status <> 'applied'"),
        ("event", "LiteLLM_ChangeRequestOutbox", "event_type <> 'applied'"),
    ],
    ids=("audit", "grant", "decision", "event"),
)
async def test_failed_approval_write_leaves_no_partial_publication_and_can_be_retried(
    agent_proposals: _AgentProposals, agent_proposal_db: str, step: str, table: str, condition: LiteralString
) -> None:
    from prisma.errors import RawQueryError

    proposal: Final = CreatePrivateAgent(config=PrivateAgentConfig(name=f"rolled-back-{step}", url=_DESTINATION))
    request, change = await agent_proposals.submit(f"{step}-failure", proposal)
    with psycopg.connect(agent_proposal_db) as db:
        db.execute(
            sql.SQL("ALTER TABLE {} ADD CONSTRAINT test_block_approval CHECK ({}) NOT VALID").format(
                sql.Identifier(table), sql.SQL(condition)
            )
        )
    try:
        with pytest.raises(RawQueryError, match="test_block_approval"):
            await agent_proposals.approve(request, change)
        assert await agent_proposals.workflow.read(_TEAM, request.request_id) == WorkflowState(
            request_id=request.request_id, current_revision=1, status="pending"
        )
        assert (
            read_rows(
                'SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_name = %s',
                (proposal.config.name,),
                database_url=agent_proposal_db,
            )
            == []
        )
        assert read_rows(
            """SELECT count(*)::int AS orphans FROM "LiteLLM_AuditLog" audit
               LEFT JOIN "LiteLLM_ChangeRequest" r ON r.audit_id = audit.id
               WHERE audit.changed_by = %s AND r.audit_id IS NULL""",
            (_DECISION.user_id,),
            database_url=agent_proposal_db,
        ) == [{"orphans": 0}]
        assert read_rows(
            'SELECT event_type FROM "LiteLLM_ChangeRequestOutbox" WHERE request_id = %s::uuid',
            (str(request.request_id),),
            database_url=agent_proposal_db,
        ) == [{"event_type": "submitted"}]
    finally:
        with psycopg.connect(agent_proposal_db) as db:
            db.execute(sql.SQL("ALTER TABLE {} DROP CONSTRAINT test_block_approval").format(sql.Identifier(table)))
    assert (await agent_proposals.approve(request, change)).status == "applied"
