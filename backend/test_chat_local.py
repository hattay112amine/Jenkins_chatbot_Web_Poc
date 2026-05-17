import asyncio
import traceback

import main


async def run_test():
    try:
        session_id = "local-test-session"
        message = "Get build frequency statistics for the Job test-failed-pipeline"
        print("Sending message:\n", message)
        resp = await main.get_agent_response(message, session_id)
        print("\nAgent response:\n", resp)
    except Exception:
        traceback.print_exc()


if __name__ == '__main__':
    asyncio.run(run_test())
