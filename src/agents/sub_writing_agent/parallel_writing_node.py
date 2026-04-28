from src.agents.sub_writing_agent.writing_state_models import WritingState, SectionState
from typing import Dict, Any
from src.agents.sub_writing_agent.writing_agent import create_writing_agent
from autogen_agentchat.messages import BaseAgentEvent, BaseChatMessage, TextMessage,StructuredMessage,ModelClientStreamingChunkEvent,ThoughtEvent,ToolCallSummaryMessage,ToolCallExecutionEvent
from autogen_agentchat.base import TaskResult
from src.core.state_models import BackToFrontData,ExecutionState
import asyncio

SECTION_WRITING_RETRIES = 3
SECTION_WRITING_RETRY_DELAY_SECONDS = 3


async def parallel_writing_node(state: WritingState) -> Dict[str, Any]:
        """并行执行所有子任务"""
        
        async def run_single_subtask(task: Dict):
            nonlocal state
            """执行单个子任务"""            
            task_prompt = f"""请根据以下内容完成写作任务：
                用户的请求是：{task['user_request']}
                当前写作子任务: {task['section']}
                论文全局分析: {task['global_analyse']}

                请开始写作：
            """
            try:
                writing_agent = create_writing_agent()
                response = await writing_agent.run(task=task_prompt)
                content = response.messages[-1].content
                state["writted_sections"][task["index"]].content = content
                await state_queue.put(BackToFrontData(step=ExecutionState.SECTION_WRITING+"_"+str(task["index"] + 1),state="generating",data=content))
                state["writted_sections"][task["index"]].completed = True
                await state_queue.put(BackToFrontData(step=ExecutionState.SECTION_WRITING+"_"+str(task["index"] + 1),state="completed",data=None))
            except Exception as e:
                # 异常上报使用 1-based step，避免 UI 误标分段编号。
                # await state_queue.put(BackToFrontData(step=ExecutionState.SECTION_WRITING+"_"+str(task["index"]),state="error",data=f"Section writing failed: {str(e)}"))
                await state_queue.put(BackToFrontData(step=ExecutionState.SECTION_WRITING+"_"+str(task["index"] + 1),state="error",data=f"Section writing failed: {str(e)}"))
                raise
        
        # 并行执行所有子任务
        # 预先初始化写作结果槽位，避免并行写入时访问不存在的索引导致越界。
        state_queue=state["state_queue"]
        global_analyse = state["global_analysis"]
        user_request = state["user_request"]
        sections = state["sections"]
        if state.get("writted_sections") is None or len(state["writted_sections"]) != len(sections):
            # state["writted_sections"] = [None for _ in sections]
            state["writted_sections"] = [SectionState() for _ in sections]
        subtasks = []
        for i in range(len(sections)):
            await state_queue.put(BackToFrontData(step=ExecutionState.SECTION_WRITING+"_"+str(i+1),state="initializing",data=None))
            dic = {
                "user_request": user_request,
                "global_analyse": global_analyse,
                "section": sections[i],
                # 列表下标为 0-based，使用 i+1 会导致 list assignment index out of range
                # "index": i+1
                "index": i
            }
            subtasks.append(dic)
        # DashScope free/low-tier models are prone to connection errors under parallel load.
        # Run sections one by one and retry each section so the workflow can complete.
        for task in subtasks:
            for attempt in range(1, SECTION_WRITING_RETRIES + 1):
                try:
                    await run_single_subtask(task)
                    break
                except Exception as e:
                    if attempt == SECTION_WRITING_RETRIES:
                        state["writted_sections"][task["index"]].content = (
                            f"本节生成失败：{str(e)}。请稍后重试该章节。"
                        )
                        state["writted_sections"][task["index"]].completed = False
                        break
                    await state_queue.put(
                        BackToFrontData(
                            step=ExecutionState.SECTION_WRITING+"_"+str(task["index"] + 1),
                            state="retrying",
                            data=f"章节写作连接失败，正在重试 {attempt}/{SECTION_WRITING_RETRIES}",
                        )
                    )
                    await asyncio.sleep(SECTION_WRITING_RETRY_DELAY_SECONDS * attempt)
        
        return state
