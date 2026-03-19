from copilot import CopilotClient, PermissionHandler
from copilot.generated.session_events import SessionEventType
import asyncio
import os


async def main():
    print("[1] Starting client...")
    client = CopilotClient()
    await client.start()
    print("[2] Client started")

    # Tell the session WHERE your repo is so it can find .github/agents/
    workspace = os.path.abspath(".")  # or full path: "/Users/udaykumar/Documents/workspace/AI/domain-specific-sll"
    print(f"[2.5] Workspace: {workspace}")

    session = await client.create_session({
        "model": "claude-sonnet-4-6",
        "streaming": True,
        "on_permission_request": PermissionHandler.approve_all,
        "workspace": workspace,   # <-- add this
    })
    print(f"[3] Session created: {session.session_id}")

    output_parts = []

    def handle_event(event):
        print(f"[EVENT] {event.type} — {str(event.data)[:120]}")
        if event.type == SessionEventType.ASSISTANT_MESSAGE:
            text = getattr(event.data, "content", "")
            if text:
                print(text, end="", flush=True)
                output_parts.append(text)
        elif event.type == SessionEventType.SESSION_IDLE:
            print("\n[Agent done]\n")
        elif event.type == SessionEventType.SESSION_ERROR:
            print(f"\n[Error]: {getattr(event.data, 'message', event.data)}\n")

    unsubscribe = session.on(handle_event)

    print("[4] Sending prompt...")
    try:
        result = await session.send_and_wait({
            # Reference agent by name only, not full path
            "prompt": "@story write a story for a banking app. Include a user checking their balance and making a transfer.",
        }, timeout=300)
        print(f"[5] send_and_wait returned: {result}")

        output_text = getattr(result.data, "content", "") if result else "".join(output_parts)
        with open("output.txt", "w") as f:
            f.write(output_text)
        print(f"[6] Written {len(output_text)} chars to output.txt")

    except TimeoutError:
        print("[ERROR] Timed out — SESSION_IDLE never received")
        if output_parts:
            with open("output.txt", "w") as f:
                f.write("".join(output_parts))
            print("Partial output saved.")

    except Exception as e:
        print(f"[ERROR] {type(e).__name__}: {e}")

    finally:
        unsubscribe()
        try:
            await client.stop()
        except ExceptionGroup as eg:
            real_errors = [e for e in eg.exceptions if "exited with code 0" not in str(e)]
            if real_errors:
                raise ExceptionGroup("errors during CopilotClient.stop()", real_errors)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nShutdown complete.")