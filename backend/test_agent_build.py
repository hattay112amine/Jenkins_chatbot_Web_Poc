import asyncio
import traceback

import main


async def run_test():
    try:
        print("Calling get_agent with empty tool list...")
        graph = await main.get_agent([])
        print("Agent graph created:", type(graph))
    except Exception as e:
        print("Agent build failed:")
        traceback.print_exc()


if __name__ == '__main__':
    asyncio.run(run_test())
