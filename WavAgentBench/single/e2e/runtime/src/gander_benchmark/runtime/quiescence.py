"""Stop model actors and drain real user-side actions before native acceptance."""
from __future__ import annotations

import asyncio
import inspect


def draining_service_type(base):
    """Cancellation of a model turn must not hide a still-running USER action.

    The action executes exactly once through the original handler. Shielding
    only retains its completion for final cleanup; no action is retried.
    """
    class DrainingUserService(base):
        def __init__(self, *args, **kwargs):
            self._active_user_actions = set()
            original = kwargs.get("user_call")
            if original is not None:
                async def invoke(name, arguments):
                    if inspect.iscoroutinefunction(original):
                        return await original(name, arguments)
                    result = await asyncio.to_thread(original, name, arguments)
                    return await result if inspect.isawaitable(result) else result

                async def tracked(name, arguments):
                    task = asyncio.create_task(invoke(name, arguments))
                    self._active_user_actions.add(task)
                    task.add_done_callback(self._active_user_actions.discard)
                    return await asyncio.shield(task)
                kwargs["user_call"] = tracked
            super().__init__(*args, **kwargs)

        async def close(self):
            await super().close()
            if self._active_user_actions:
                await asyncio.gather(*tuple(self._active_user_actions), return_exceptions=True)
    return DrainingUserService


async def quiesce_episode(simulators, bundle):
    # The business engine remains alive for the native evaluator. Closing the
    # simulator stops its app-server and drains accepted USER actions first.
    for simulator in simulators:
        await simulator.close()
    await bundle.quiesce()
