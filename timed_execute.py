import inspect
import logging
import time

import execution

logger = logging.getLogger(__name__)

# Print per-node execution times, e.g. "UNETLoader#134 executed in: 0.22s"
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
