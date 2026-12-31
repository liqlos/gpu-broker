import asyncio
import contextlib
import subprocess

REAP_SECONDS = 2.0
hanging = {}


def exit_code(child):
    return child.poll() if hasattr(child, "poll") else child.returncode


def refuse_while_hanging(program):
    alive = [child for child in hanging.get(program, ()) if exit_code(child) is None]
    if not alive:
        hanging.pop(program, None)
        return
    hanging[program] = alive
    raise TimeoutError(f"{program} still hangs from an earlier call")


async def reap(child, program):
    with contextlib.suppress(ProcessLookupError):
        child.kill()
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(child.wait(), REAP_SECONDS)
    if child.returncode is None:
        hanging.setdefault(program, []).append(child)


async def communicate(child, program, timeout):
    try:
        return await asyncio.wait_for(child.communicate(), timeout)
    finally:
        if child.returncode is None:
            await asyncio.shield(reap(child, program))


def run(args, timeout):
    program = str(args[0])
    refuse_while_hanging(program)
    child = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True, errors="replace")
    try:
        output, errors = child.communicate(timeout=timeout)
    except BaseException:
        child.kill()
        try:
            child.wait(REAP_SECONDS)
        except subprocess.TimeoutExpired:
            hanging.setdefault(program, []).append(child)
        raise
    finally:
        for stream in (child.stdout, child.stderr):
            stream.close()
    return subprocess.CompletedProcess(args, child.returncode, output, errors)
