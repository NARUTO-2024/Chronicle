"""Private, credential-free engine process, installed only in a third container.

Its stdin is controlled by the host broker. Neither Codex actor can access it.
Only official allowlisted business tool calls are accepted from the back brain.
"""
import contextlib
import copy
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback


def function_schema(tool):
    value = tool.get("function", tool)
    return {"type":"function", "name":value["name"], "description":value.get("description", ""),
            "inputSchema":value.get("parameters", {"type":"object", "properties":{}})}


def expected_toolsandbox_mapping(source_tools, allow_list, deny_list, role):
    # The frozen registry stores tool contracts, including allowlisted tools
    # that a scenario also denies. Match the original get_available_tools
    # predicate on execution names before selecting role and retained alias.
    # None means unrestricted; an empty allow list means no tools.
    return {tool["agent_facing_name"]:tool["name"]
            for tool in source_tools.values()
            if (allow_list is None or tool["name"] in allow_list)
            and (deny_list is None or tool["name"] not in deny_list)
            and role in tool["visible_to"]}


def require_toolsandbox_mapping(expected, actual, role):
    if expected == actual:
        return
    # Diagnostics contain only public tool identifiers, never credentials,
    # arguments, business state, source code or environment values.
    difference = {"role":role,
        "missing_aliases":sorted(set(expected) - set(actual)),
        "unexpected_aliases":sorted(set(actual) - set(expected)),
        "execution_name_mismatches":{
            alias:{"expected":expected[alias], "actual":actual[alias]}
            for alias in sorted(set(expected) & set(actual))
            if expected[alias] != actual[alias]}}
    message = ("Original tool scrambling could not be restored" if role == "AGENT"
               else "Original user tool mapping changed")
    raise ValueError(message + ": " + json.dumps(difference, sort_keys=True))


class Tau:
    def __init__(self, packet):
        from tau2.data_model.tasks import Task
        self.native = packet["environment"]["native"]
        module, name = self.native["factory"].rsplit(".", 1)
        self.factory = getattr(importlib.import_module(module), name)
        self.kwargs = self.native.get("factory_kwargs", {})
        constants=importlib.import_module("tau2.domains."+self.native["domain"]+".utils")
        database_audit={}
        for source_key,constant in (("initial_database",self.native["domain"].upper()+"_DB_PATH"),
                                    ("initial_user_database",self.native["domain"].upper()+"_USER_DB_PATH")):
            declaration=self.native.get(source_key)
            if not declaration:continue
            dbpath=Path(getattr(constants,constant))
            actual=hashlib.sha256(dbpath.read_bytes()).hexdigest()
            if actual!=declaration["sha256"]:raise ValueError("Original database file changed: "+source_key)
            database_audit[source_key]={"sha256":actual,"expected_sha256":declaration["sha256"],"equal":True}
        self.env = self.factory(**self.kwargs)
        data = dict(packet["original_requirements"])
        data.update(id=packet["source_id"], evaluation_criteria=None)
        self.task = Task.model_validate(data)
        initial = self.task.initial_state
        self.history = list(initial.message_history or []) if initial else []
        self.env.set_state(initialization_data=initial.initialization_data if initial else None,
                           initialization_actions=initial.initialization_actions if initial else None,
                           message_history=self.history)
        self.schemas = [function_schema(t.openai_schema) for t in self.env.get_tools()]
        self.names = {t["name"] for t in self.schemas}
        self.user_schemas = [function_schema(t.openai_schema) for t in self.env.get_user_tools()] if self.env.user_tools else []
        self.user_names = {t["name"] for t in self.user_schemas}
        for source_key,names in (("agent_tools",self.names),("user_tools",self.user_names)):
            expected_names={t["name"] for t in self.native.get(source_key,[])}
            if names!=expected_names:raise ValueError("Original tool names changed: "+source_key)
        self.instructions = self.env.get_policy()
        self.count = 0
        self.user_count = 0
        self.initialization_audit = {"domain": self.native["domain"], "native_factory": self.native["factory"],
            "factory_kwargs": self.kwargs, "assistant_tools": sorted(self.names), "user_tools": sorted(self.user_names),
            "same_environment_for_both_roles": True,
            "database_artifacts":database_audit,"original_tool_names_match":True,
            "initial_state_sha256": hashlib.sha256(json.dumps(self.snapshot(),sort_keys=True,default=str).encode()).hexdigest()}

    def public(self, role, text):
        from tau2.data_model.message import AssistantMessage, UserMessage
        cls = UserMessage if role == "user" else AssistantMessage
        self.history.append(cls(role=role, content=text))

    def call(self, name, arguments):
        from tau2.data_model.message import AssistantMessage, ToolCall
        if name not in self.names:
            raise ValueError("Tool unavailable to assistant")
        self.count += 1
        call = ToolCall(id="business_"+str(self.count), name=name, arguments=arguments)
        response = self.env.get_response(call)
        self.history.extend([AssistantMessage(role="assistant", tool_calls=[call]), response])
        return response.model_dump(mode="json")

    def snapshot(self):
        return {"domain":self.native["domain"], "business_state":self.env.tools.db.model_dump(mode="json"),
                "user_device_state":self.env.user_tools.db.model_dump(mode="json") if self.env.user_tools else None}

    def user_call(self, name, arguments):
        from tau2.data_model.message import UserMessage, ToolCall
        if name not in self.user_names:
            raise ValueError("Tool unavailable to user")
        self.user_count += 1
        call = ToolCall(id="user_business_"+str(self.user_count), name=name, arguments=arguments, requestor="user")
        response = self.env.get_response(call)
        self.history.extend([UserMessage(role="user", tool_calls=[call]), response])
        return response.model_dump(mode="json")



class ToolSandbox:
    def __init__(self, packet):
        from freezegun import freeze_time
        from tool_sandbox.common.execution_context import ExecutionContext, DatabaseNamespace, RoleType, set_current_context
        from tool_sandbox.common.tool_discovery import ToolBackend
        from tool_sandbox.scenarios import named_scenarios
        from tool_sandbox.common.tool_conversion import convert_to_openai_tools
        import polars as pl
        self.native = packet["environment"]["native"]
        clock = self.native["materialization_clock"]
        os.environ["TZ"]=clock["timezone"]
        time.tzset()
        self.clock = freeze_time(clock["utc"])
        self.clock.start()
        random.seed(clock["random_seed"])
        self.scenario = named_scenarios(preferred_tool_backend=ToolBackend.DEFAULT)[self.native["scenario_name"]]
        self.ctx = copy.deepcopy(self.scenario.starting_context)
        # Restore the exact saved business tables; preserve scenario matching rules.
        saved = self.native["starting_context"]
        for setting in ("tool_allow_list", "tool_deny_list", "tool_augmentation_list"):
            expected_setting = self.native.get(setting, saved.get(setting))
            actual_setting = getattr(self.ctx, setting)
            normalized_expected = sorted(str(x) for x in (expected_setting or []))
            normalized_actual = sorted(str(x) for x in (actual_setting or []))
            if normalized_expected != normalized_actual:
                raise ValueError("Original tool setting changed: " + setting)
        self.initialization_audit = {"source_dialogue_replayed": False,
            "source_dialogue_rows_not_replayed": len(saved["_dbs"].get("SANDBOX", [])),
            "clock": clock, "business_tables": {}}
        for name, rows in saved["_dbs"].items():
            ns = DatabaseNamespace[name]
            if ns == DatabaseNamespace.SANDBOX:
                # Original example turns are not this actual conversation.
                # Preserve every business table below, then initialize a fresh
                # dialogue table for the real user/model events of this run.
                continue
            # Saved _dbs includes historical snapshot indices from scenario
            # setup/few-shot messages. Preserve the latest business contents,
            # rebasing only the index to this new conversation's initial state.
            latest=max(row['sandbox_message_index'] for row in rows)
            current=[{**row,'sandbox_message_index':0} for row in rows if row['sandbox_message_index']==latest]
            self.ctx._dbs[ns] = pl.from_dicts(current, schema=ExecutionContext.dbs_schemas[ns])
            expected = hashlib.sha256(json.dumps(current,sort_keys=True,default=str).encode()).hexdigest()
            restored = hashlib.sha256(json.dumps(self.ctx._dbs[ns].to_dicts(),sort_keys=True,default=str).encode()).hexdigest()
            if expected != restored:
                raise ValueError("Original business state changed during initialization: " + name)
            self.initialization_audit["business_tables"][name] = {"source_latest_rows":len(current),
                "source_latest_snapshot_index":latest,"restored_snapshot_index":0,
                "source_rebased_sha256":expected,"restored_sha256":restored,"equal":True}
        # The old scenario's instructions/dialogue are not this rollout. Clear only
        # SANDBOX, retaining all actual business state and the original evaluator.
        self.ctx._dbs[DatabaseNamespace.SANDBOX] = ExecutionContext()._dbs[DatabaseNamespace.SANDBOX]
        self.ctx.trace_tool = True
        set_current_context(self.ctx)
        available = self.ctx.get_available_tools(scrambling_allowed=True)
        self.tools = {k:v for k,v in available.items()
                      if RoleType.AGENT in getattr(v, "visible_to", (RoleType.AGENT,))}
        self.user_tools = {k:v for k,v in available.items() if RoleType.USER in getattr(v,"visible_to",())}
        # Official wrappers write tool traces into SANDBOX for native evaluation.
        self.ctx.interactive_console.locals.update({f.__name__:f for f in [*self.tools.values(),*self.user_tools.values()]})
        self.schemas = [function_schema(t) for t in convert_to_openai_tools(self.tools)]
        self.user_schemas = [function_schema(t) for t in convert_to_openai_tools(self.user_tools)]
        source_tools = self.native["tools"]
        expected = expected_toolsandbox_mapping(source_tools, self.ctx.tool_allow_list,
                                                self.ctx.tool_deny_list, "AGENT")
        actual = {alias:fn.__name__ for alias,fn in self.tools.items()}
        require_toolsandbox_mapping(expected, actual, "AGENT")
        expected_user = expected_toolsandbox_mapping(source_tools, self.ctx.tool_allow_list,
                                                     self.ctx.tool_deny_list, "USER")
        require_toolsandbox_mapping(expected_user,
            {alias:fn.__name__ for alias,fn in self.user_tools.items()}, "USER")
        contracts = {}
        for alias, fn in {**self.tools, **self.user_tools}.items():
            source_tool = source_tools[fn.__name__]
            current_source = inspect.getsource(fn)
            same = str(inspect.signature(fn)) == source_tool["signature"] and inspect.getdoc(fn) == source_tool["description"] and current_source == source_tool["source_definition"]
            if not same:
                raise ValueError("Original tool implementation changed: " + alias)
            contracts[alias] = {"execution_name":fn.__name__,"source_sha256":hashlib.sha256(current_source.encode()).hexdigest()}
        self.initialization_audit.update(tool_alias_mapping=actual,user_tool_alias_mapping=expected_user,tool_contracts=contracts,
            original_settings_match=True, tool_schema_sha256=hashlib.sha256(json.dumps(self.schemas,sort_keys=True).encode()).hexdigest())
        self.instructions = "Use only the supplied business tools and their actual schemas for business actions and queries. Tool names/descriptions may be intentionally obfuscated by the original benchmark. The scenario has its own virtual clock; the operating system date and Codex current-date metadata are not evidence of scenario time. Obtain scenario time only from an available original tool or information actually provided by the user. If a capability or information is missing, explain that limitation rather than inventing a substitute. Files in the actor workspace are not the authoritative business database."
        agent_policy = packet["original_requirements"].get("agent_policy", [])
        original_agent_instructions = [row["content"] for row in agent_policy
            if row.get("sender")=="SYSTEM" and row.get("recipient")=="AGENT" and isinstance(row.get("content"),str)]
        self.instructions = "\n".join(original_agent_instructions + [self.instructions])
        self.initialization_audit["original_agent_policy_sha256"] = hashlib.sha256(json.dumps(original_agent_instructions).encode()).hexdigest()
        self.count = 0

    def add(self, message):
        from attrs import asdict
        from tool_sandbox.common.execution_context import DatabaseNamespace, get_current_context
        self.ctx = get_current_context()
        self.ctx.add_to_database(DatabaseNamespace.SANDBOX, [asdict(message)])

    def public(self, role, text):
        from tool_sandbox.common.message_conversion import Message
        from tool_sandbox.common.execution_context import RoleType
        sender, recipient = (RoleType.USER, RoleType.AGENT) if role == "user" else (RoleType.AGENT, RoleType.USER)
        self.add(Message(sender=sender, recipient=recipient, content=text, conversation_active=True))

    def call(self, name, arguments):
        return self._call(name, arguments, user=False)

    def user_call(self, name, arguments):
        return self._call(name, arguments, user=True)

    def _call(self, name, arguments, *, user):
        from tool_sandbox.common.execution_context import DatabaseNamespace, RoleType, get_current_context
        from tool_sandbox.common.message_conversion import Message, openai_tool_call_to_python_code
        from tool_sandbox.roles.execution_environment import ExecutionEnvironment
        from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageToolCall, Function
        available = self.user_tools if user else self.tools
        if name not in available:
            raise ValueError("Tool unavailable to requested role")
        self.count += 1
        ident = "business_"+str(self.count)
        call = ChatCompletionMessageToolCall(id=ident,type="function",function=Function(name=name,arguments=json.dumps(arguments)))
        code = openai_tool_call_to_python_code(call,set(available),available[name].__name__)
        self.add(Message(sender=RoleType.USER if user else RoleType.AGENT, recipient=RoleType.EXECUTION_ENVIRONMENT,
                         content=code, openai_tool_call_id=ident, openai_function_name=name))
        ExecutionEnvironment().respond()
        self.ctx = get_current_context()
        row = self.ctx.get_database(DatabaseNamespace.SANDBOX).to_dicts()[-1]
        return {"content":row["content"],"error":row.get("tool_call_exception"),"call_id":ident,
                "conversation_active":row.get("conversation_active")}

    def snapshot(self):
        from tool_sandbox.common.execution_context import DatabaseNamespace, get_current_context
        self.ctx = get_current_context()
        return {str(ns):self.ctx.get_database(ns).to_dicts() for ns in DatabaseNamespace if ns != DatabaseNamespace.SANDBOX}



def main():
    output = sys.stdout
    # All source imports, loggers and tool output are private stderr, not protocol.
    with contextlib.redirect_stdout(sys.stderr):
        packet = json.loads(sys.stdin.readline())
        engine = Tau(packet) if packet["benchmark"] == "tau2-bench" else ToolSandbox(packet)
    output.write(json.dumps({"ok":True,"schemas":engine.schemas,"instructions":engine.instructions,
                            "snapshot":engine.snapshot(), "user_schemas":getattr(engine,"user_schemas",[]),
                            "initialization_audit":getattr(engine,"initialization_audit",{})},default=str)+"\n"); output.flush()
    for line in sys.stdin:
        try:
            req=json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                if req["op"] == "call":value=engine.call(req["name"],req["arguments"])
                elif req["op"] == "user_call":value=engine.user_call(req["name"],req["arguments"])
                elif req["op"] == "snapshot":value=engine.snapshot()
                elif req["op"] == "public":value=engine.public(req["role"],req["text"])
                else:raise ValueError("Unknown trusted operation")
            response={"ok":True,"result":value}
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            response={"ok":False,"error_type":type(exc).__name__,"message":str(exc)[:1500]}
        output.write(json.dumps(response,default=str)+"\n");output.flush()


if __name__ == "__main__":
    main()
