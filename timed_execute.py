import inspect
import logging
import os
import time

import execution

logger = logging.getLogger(__name__)


def _install():
    """Wrap execution.execute to log per-node execution times,
    e.g. "UNETLoader#134 executed in: 0.22s"."""
    _origin_execute = execution.execute

    if inspect.iscoroutinefunction(_origin_execute):
        async def _timed_execute(server, dynprompt, caches, current_item, extra_data, executed, prompt_id, execution_list, *args, **kwargs):
            class_type = dynprompt.get_node(current_item)['class_type']
            start = time.perf_counter()
            result = await _origin_execute(server, dynprompt, caches, current_item, extra_data, executed, prompt_id, execution_list, *args, **kwargs)
            logger.info("%s#%s executed in: %.2fs", class_type, current_item, time.perf_counter() - start)
            return result
    else:
        def _timed_execute(server, dynprompt, caches, current_item, extra_data, executed, prompt_id, execution_list, *args, **kwargs):
            class_type = dynprompt.get_node(current_item)['class_type']
            start = time.perf_counter()
            result = _origin_execute(server, dynprompt, caches, current_item, extra_data, executed, prompt_id, execution_list, *args, **kwargs)
            logger.info("%s#%s executed in: %.2fs", class_type, current_item, time.perf_counter() - start)
            return result

    execution.execute = _timed_execute


# Opt in with AB_NODES_TIMED_EXECUTE=1 (off by default).
if os.environ.get("AB_NODES_TIMED_EXECUTE", "0") == "1":
    _install()
