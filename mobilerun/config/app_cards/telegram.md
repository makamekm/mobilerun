# Telegram App Guide

## Opening the intended chat
- The global search field at the top is only for finding chats, channels, and messages. Text entered there is never a chat message.
- If global search is already open with an unrelated query, clear it or go back before searching for the requested contact.
- Select the matching chat result, then verify that the chat header shows the intended recipient and that the message composer labeled `Сообщение` is visible before typing.

## Composing and sending a message
- Never assume the message composer is focused merely because a chat result was tapped or the keyboard is visible.
- Prefer `type` with the exact index of the `Сообщение` EditText. Use `type` without an index only when the current device state explicitly identifies the message composer as the focused element.
- Send by tapping the visible `Отправить` control (paper-plane button). Do not use the Enter system button to send a Telegram message.

## Verifying delivery
- A message is sent only when its text appears as a non-editable message item in the intended chat and the composer no longer contains that draft.
- The same text inside global search, an EditText, the composer, search results, or keyboard suggestions is not evidence that the message was sent.
- Verification is observational. Do not tap or long-press the sent message merely to verify it, because that opens the message context menu.
