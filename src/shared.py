import asyncio
import functools
import time
from concurrent.futures import ThreadPoolExecutor

WORKERS = ThreadPoolExecutor(max_workers=6, thread_name_prefix="broker-work")


async def off_loop(work, *args, **options):
    return await asyncio.get_running_loop().run_in_executor(WORKERS, functools.partial(work, *args, **options))


class Shared:
    def __init__(self):
        self.tasks = {}
        self.facts = {}

    def start(self, key, work):
        task = self.tasks.get(key)
        if task is None or task.done():
            task = asyncio.ensure_future(work())
            self.tasks[key] = task
            task.add_done_callback(functools.partial(self.finished, key))
        return task

    def finished(self, key, task):
        if self.tasks.get(key) is task:
            del self.tasks[key]
        if not task.cancelled():
            task.exception()

    async def join(self, key, work):
        return await asyncio.shield(self.start(key, work))

    def owns(self, key):
        return self.tasks.get(key) is asyncio.current_task()

    def fact(self, key, max_age, work):
        known = self.facts.get(key)
        if known is None or time.monotonic() - known["at"] > max_age:
            self.start(("fact", key), functools.partial(self.learn, key, work))
        return known

    async def learn(self, key, work):
        value, error = None, None
        try:
            value = await work()
        except Exception as exc:
            error = getattr(exc, "detail", None) or str(exc)[:1000] or type(exc).__name__
        if self.owns(("fact", key)):
            self.facts[key] = {"at": time.monotonic(), "value": value, "error": error}

    def forget(self, *keys):
        for key in keys:
            self.facts.pop(key, None)
            self.tasks.pop(key, None)
            self.tasks.pop(("fact", key), None)

    async def settle(self):
        while self.tasks:
            await asyncio.gather(*self.tasks.values(), return_exceptions=True)
            await asyncio.sleep(0)
