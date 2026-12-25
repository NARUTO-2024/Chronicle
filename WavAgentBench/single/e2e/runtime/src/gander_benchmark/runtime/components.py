"""Builtin Gander components and factories for independently replaceable systems."""
from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from types import SimpleNamespace

from .contracts import (ComponentContext, FrontendContext, LifecycleGateway,
                        load_factory, require_frontend, require_harness)


DEFAULT_PLUGINS = {
    "backend": "gander_benchmark.runtime.components:codex_backend",
    "harness": "gander_benchmark.runtime.components:gander_harness",
    "frontend": "gander_benchmark.runtime.components:qwen_frontend",
}


class CodexBackend:
    def __init__(self, context):
        from gander_snapshot.backend_adapter import vendor_imports
        from gander_runtime.providers.codex import CodexProviderConfig, CodexWorkerProvider
        from snapshot_runtime.docker_backend import factory
        imports = vendor_imports()
        env = context.environment
        directory = Path(env["run_dir"])
        home, workspace = directory / "private_backend_home", directory / "private_backend_workspace"
        for path in (home, workspace):
            path.mkdir(exist_ok=True, mode=0o700)
        (home / "config.toml").write_text('model="qwen3.8-max"\n')
        for name in ("auth.json", "models_cache.json", "version.json"):
            (home / name).write_text("{}\n")
        business = context.business
        self.native = CodexWorkerProvider(CodexProviderConfig(
            cwd=str(workspace), runtime_dir=str(home), codex_home=str(home),
            model="qwen3.8-max", sandbox="danger-full-access", approval_policy="never",
            runtime_profile="task_scoped", side_query_timeout_sec=180),
            app_server_factory=factory(
                docker_bin=env["docker_bin"], container=env["backend_container"],
                trace=context.trace, host_directory=home,
                container_home=env["container_codex_home"], workspace=env["workspace"],
                codex_bin=env["runtime_root"] + "/codex",
                business_tools=business.schemas if business else (),
                business_call=business.call if business else None,
                business_instructions=context.instructions))
        self.name = self.native.name
        self.relay = imports["QwenStdioRelay"](
            docker_bin=env["docker_bin"], container=env["backend_container"],
            audit_path=directory / "private_trace/backend_qwen_relay.jsonl",
            port=18088, timeout=300, proxy_path=env["runtime_root"] + "/container_response_proxy.py",
            secure_exec_path=None, python_bin=env["helper_python"]["backend_container"],
            **context.api_kwargs)

    async def start(self):
        await self.relay.start()
        await self.native.warmup()

    async def close(self):
        # Harness.close() stops the provider before this transport is removed.
        await self.relay.close()


def codex_backend(context):
    return CodexBackend(context)


class GanderHarness:
    def __init__(self, context, backend):
        from gander_runtime.gateway import GanderGateway, ProviderRegistry
        from gander_runtime.supervision import TaskLedger

        class DeliveredContextGateway(GanderGateway):
            def _context_candidates(self, task, capabilities, *, include_media):
                candidates = super()._context_candidates(task, capabilities, include_media=include_media)
                lineage = [t for t in self.ledger.list_tasks(task.owner_id)
                           if t.project_id == task.project_id and t.lineage_id == task.lineage_id]
                ids = {t.task_id for t in lineage}
                refs = {f"turn:{t.source_voice_session_id}:{t.source_turn_id}" for t in lineage}
                for command in self.ledger.list_provider_commands(task.owner_id):
                    if command.task_id in ids and command.state == "sent" and command.message.source_turn:
                        turn = command.message.source_turn
                        refs.add(f"turn:{turn.voice_session_id}:{turn.turn_id}")
                return [c for c in candidates if c["kind"] == "turn" and c["ref"] in refs]

            async def context_fetch(self, **kwargs):
                if not kwargs.get("refs") and not kwargs.get("query") and not kwargs.get("kinds"):
                    kwargs["kinds"] = ("turn",)
                return await super().context_fetch(**kwargs)

        ledger = TaskLedger(Path(context.environment["run_dir"]) / "private_trace/ledger.sqlite3")
        self.native = DeliveredContextGateway(None, ProviderRegistry((backend.native,)),
                                             ledger=ledger, mode="lean", provider_start_timeout_s=120)
        self.closed = False

    def tasks(self, owner_id):
        return self.native.ledger.list_tasks(owner_id)

    def runs(self, owner_id):
        return self.native.ledger.list_runs(owner_id)

    async def close(self):
        if self.closed:
            return
        await self.native.close()
        self.native.ledger.close()
        self.closed = True


def gander_harness(context, backend):
    return GanderHarness(context, backend)


class QwenFrontend:
    def __init__(self, context):
        from gander_snapshot.backend_adapter import vendor_imports
        imports = vendor_imports()
        self.client = imports["NativeQwenResponsesClient"](
            trace=context.component.trace, **context.component.api_kwargs)
        self.native = imports["QwenFrontend"](
            context.harness.native, context.owner_id, context.episode_id,
            on_public_reply=context.on_public_reply, trace=context.component.trace,
            client=self.client, provider_name=context.component.options["backend_name"],
            goal_version=context.goal_version, system_prompt=context.system_prompt,
            max_output_tokens=int(context.component.options.get("frontend_max_output_tokens", 2048)))

    def __getattr__(self, name):
        return getattr(self.native, name)

    async def close(self):
        await self.native.close()
        await self.client.close()


def qwen_frontend(context):
    if not isinstance(context.harness, GanderHarness):
        raise TypeError("Builtin QwenFrontend uses Gander schemas; select the frontend matching your new harness")
    return QwenFrontend(context)


class ComponentBundle:
    """The preserved episode controller sees lifecycle only, not harness APIs."""
    def __init__(self, context, backend, harness, frontend_factory, cleanup, observer_factory, speech=None):
        self.context = context
        self.config, self.trace, self.docker = context.environment, context.trace, context.docker
        self.business = context.business
        self.backend, self.harness = backend, harness
        self.gateway = LifecycleGateway(harness)
        self.provider = SimpleNamespace(name=backend.name)
        self.client = None
        self._cleanup, self._observer_factory = cleanup, observer_factory
        self.closed = False
        self.quiesced = False
        self.frontend = None

        def frontend_cls(_gateway, owner_id, episode_id, **kwargs):
            context.options["backend_name"] = backend.name
            frontend_context = FrontendContext(
                context, harness, owner_id, episode_id, kwargs["on_public_reply"],
                kwargs["goal_version"], kwargs["system_prompt"])
            if speech:
                from ..speech import SpeechFrontend
                frontend = SpeechFrontend(frontend_factory, frontend_context, speech)
            else:
                frontend = frontend_factory(frontend_context)
            require_frontend(frontend)
            self.frontend = frontend
            return frontend
        self.frontend_cls = frontend_cls

    async def start(self):
        await self.backend.start()
        return self

    def observer(self, on_observation):
        return self._observer_factory(on_observation)

    async def quiesce(self):
        """Stop this episode's writers but keep Docker and business state alive."""
        if self.quiesced:
            return
        if self.frontend:
            await self.frontend.close()
        await self.harness.close()
        await self.backend.close()
        self.quiesced = True

    async def close(self):
        if self.closed:
            return
        self.closed = True
        errors = []
        if not self.quiesced:
            try:
                await self.quiesce()
            except Exception as error:
                errors.append(error)
        if self.business:
            try:
                await asyncio.to_thread(self.business.close)
            except Exception as error:
                errors.append(error)
        # Evaluators have already run through the snapshot hook at this point.
        await asyncio.to_thread(self._cleanup, self.config)
        if errors:
            raise RuntimeError("Agent shutdown failed: " + ", ".join(type(e).__name__ for e in errors))


def build_bundle(environment, trace, *, permission_policy=None, api_kwargs=None, plugins=None, component_options=None, speech=None):
    from gander_snapshot import backend_adapter as original
    from snapshot_runtime.business_runtime import BusinessRuntime
    from gander_snapshot.permission_adapter import render_backend_permission
    plugins = {**DEFAULT_PLUGINS, **(plugins or {})}
    original.vendor_imports()
    directory = Path(environment["run_dir"])
    docker = original.Docker(environment["docker_bin"], directory)
    business = BusinessRuntime(environment, docker) if environment["environment_kind"] == "structured" else None
    permission = render_backend_permission(permission_policy, directory / "frozen/backend_permission.rendered.md")
    instructions = (business.instructions if business else "") + "\n" + permission
    if environment["environment_kind"] == "office":
        native = original.office_native_instructions(original.read_json(directory / "frozen/original_source.json"))
        (directory / "frozen/native_environment_instructions.md").write_text(native)
        instructions = native + "\n" + instructions
    original.write_initialization_receipt(environment, business)
    context = ComponentContext(environment, trace, docker, business, dict(api_kwargs or {}), instructions,
                               dict(component_options or {}))
    backend = load_factory(plugins["backend"])(context)
    harness = load_factory(plugins["harness"])(context, backend)
    require_harness(harness)
    observer_template = SimpleNamespace(config=environment)
    return ComponentBundle(context, backend, harness, load_factory(plugins["frontend"]),
        original.cleanup_environment,
        lambda on_observation: original.BackendBundle.observer(observer_template, on_observation), speech=speech)


def portable_frontend_boundary(frontend, trace_rows):
    """Plugins may export their own real input history; no Gander slate is added."""
    if hasattr(frontend, "export_frontend_history"):
        return frontend.export_frontend_history(trace_rows)
    from gander_snapshot.history_export import canonical_frontend, frontend_boundary
    if isinstance(frontend, QwenFrontend):
        return frontend_boundary(frontend, trace_rows)
    return {"history": frontend.history, "canonical": canonical_frontend(frontend.history),
            "actual_api_requests_before_cut": [r for r in trace_rows if r.get("event_type") == "frontend_request"],
            "note": "Plugin history; no reconstruction using Gander tool schemas."}
