from __future__ import annotations

from ..decision_models import DecisionContract
from .contracts import ACTIONS
from .parsing import OBSERVATION_LIMIT


CARDS = {
    "clarification_specialist": (
        "Expected input: the user dialogue and explicit unresolved or ambiguous requirements. "
        "Expected output: one minimal user question or a report that no clarification is needed. "
        "Can: request missing user-provided values and disambiguate intent. "
        "Cannot: inspect or mutate the environment, use tools, or invent missing values."
    ),
    "personal_context_retriever": (
        "Expected input: a request requiring facts from contacts, messages, or reminders, including temporal filters. "
        "Expected output: retrieved personal-context facts with normalized time evidence and remaining gaps. "
        "Can: read contacts, messages, and reminders and use time tools to interpret their dates or recency. "
        "Cannot: modify personal data, send messages, change device settings, or query world information."
    ),
    "world_information_retriever": (
        "Expected input: a request requiring map, weather, time, stock, holiday, currency, unit, or calculation facts. "
        "Expected output: external or computed facts with tool evidence and remaining gaps. "
        "Can: use world-information, current-location, temporal, and calculation tools. "
        "Cannot: read personal records, mutate user data, send messages, or change device settings."
    ),
    "device_state_recovery_specialist": (
        "Expected input: observable device state or a tool failure related to connectivity, location, or battery settings. "
        "Expected output: inspected or changed device state with tool evidence and remaining failures. "
        "Can: inspect and change the available device settings. "
        "Cannot: retrieve personal/world information or perform the user's final transaction."
    ),
    "transactional_action_executor": (
        "Expected input: a requested message, reminder, or contact mutation with enough user intent to resolve its targets and parameters. "
        "Expected output: normalized transaction parameters, the attempted mutation, and its tool result including any error. "
        "Can: read relevant personal context, resolve time and location parameters, create/modify/remove contacts or reminders, and send messages. "
        "Cannot: change device settings, perform unrelated world research, or claim verification without evidence."
    ),
    "outcome_verifier": (
        "Expected input: a claimed result or requested postcondition that can be checked with available read tools. "
        "Expected output: evidence-supported verification status and a concise final user response when justified. "
        "Can: use read-only personal, world, time, location, and device tools to check observable outcomes. "
        "Cannot: mutate personal data or device settings, or treat an unsupported claim as proof."
    ),
    "STOP": (
        "Emit the latest un-emitted final response candidate, terminate the episode, and submit the resulting "
        "world trajectory to the official evaluator. Use STOP only when the current evidence justifies finishing; "
        "final_response_ready means a candidate exists, not that it is correct."
    ),
}

CONTRACT = DecisionContract(
    name="next_toolsandbox_action",
    instructions=(
        "Choose one next capability executor or STOP from the observed state. The router cannot call tools and must "
        "not assume hidden milestones. Prefer the capability that resolves the current state, error or evidence gap."
    ),
    options=tuple((name, CARDS[name]) for name in ACTIONS),
)


BASE_SCHEMA = (
    'Return exactly one JSON object: {"artifact_type":"capability_report","status":"useful|needs_input|'
    'complete|infeasible|unverified|no_progress","observations":[],"resolved_requirements":[],'
    '"unresolved_requirements":[],"message_to_user":null,"confidence":0.0}. '
    f"Include at most {OBSERVATION_LIMIT} short, distinct observations and omit repeated facts. "
    "Do not reveal chain-of-thought. Ground observations in the supplied state or tool results. "
    "Use available tools when the role needs observable evidence or must perform an action; do not report "
    "useful or complete solely from an unsupported artifact claim. "
    "Except for a needs_input clarification question, message_to_user is only a candidate response: "
    "the harness keeps it internal until the router selects STOP."
)


ARTIFACT_ONLY_INSTRUCTIONS = (
    " Tool use for this dispatch is finished. In this response, return exactly one JSON artifact based on the "
    "evidence already available. Do not make or write any tool call, including <tool_call> markup. "
    "If evidence or an action is missing, report it in unresolved_requirements and reflect it in the status."
)

CONTINUATION_INSTRUCTIONS = (
    " The tool_journal records actual earlier tool calls in execution order, including failures. "
    "Use continuation to locate your previous dispatch and inspect changes after it. "
    "Read the latest observed device values and their sources before acting; a successful write is "
    "evidence of its effect, and a later observation supersedes an earlier one. "
    "Agent reports and drafts are claims, including your own previous report. "
    "Use the user dialogue for the requested content and the journal for lookups and transactions. "
    "Continue the pending work with your assigned tools. A failed action remains incomplete, "
    "and an already successful mutation for the same request should not be repeated."
)

CURRENT_STATE_INSTRUCTIONS = (
    " current_state is derived from tools and updates before each request. Use the latest device values "
    "and active blockers. A repaired prerequisite does not complete a failed transaction. "
    "Use tool facts and user dialogue to carry out your role. Do not suggest routing actions. "
    "Set message_to_user only for a user clarification question or a final response at complete or infeasible."
)


def executor_prompt(role: str) -> str:
    common = " You are one capability executor in a sequential multi-agent system. " + BASE_SCHEMA
    if role == "clarification_specialist":
        return (
            CARDS[role] + common
            + " Set status=needs_input and message_to_user to one concise question only when the missing value must come from the user."
        )
    if role == "outcome_verifier":
        return (
            CARDS[role] + common
            + " Set status=complete only after a supported postcondition; provide a candidate final message_to_user."
        )
    if role == "single_agent":
        return (
            "You are the single-agent baseline with all tools. Continue from the shared dialogue and state. "
            "Use tools when needed. Ask one question with status=needs_input, or finish with status=complete/infeasible "
            "and message_to_user. A needs_input question is delivered immediately; a terminal response is delivered "
            "only when the workflow stops. " + BASE_SCHEMA
        )
    return CARDS[role] + common
