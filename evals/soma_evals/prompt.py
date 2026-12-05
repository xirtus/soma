# SPDX-License-Identifier: Apache-2.0
"""The one prompt format every model sees. Changing it changes PROMPT_FORMAT."""

SYSTEM = (
    "You are an expert systems programmer working in Rust. You are given a task and the files you may "
    "change. Hidden tests decide whether your change is correct.\n\n"
    "Reply with your changes in ONE of these two forms and nothing that could be confused with them:\n\n"
    "A) The whole new file, in a fenced block whose first line names the path:\n"
    "```rust path=src/lib.rs\n<entire file>\n```\n\n"
    "B) One or more search/replace edits. The SEARCH text must match the current file exactly and "
    "match only one place:\n"
    "src/lib.rs\n<<<<<<< SEARCH\n<existing lines>\n=======\n<new lines>\n>>>>>>> REPLACE\n\n"
    "Only the listed editable files may change. Do not add dependencies. Do not write tests."
)


def build_messages(task):
    parts = [f"# Task: {task.title}\n", task.prompt_text().strip(), ""]
    for label, paths in (("Editable file", task.editable), ("Read-only context file", task.context)):
        for rel in paths:
            body = (task.workspace / rel).read_text()
            parts.append(f"## {label}: {rel}\n```rust\n{body.rstrip()}\n```\n")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(parts)}]
