const form = document.querySelector("#chat-form");
const input = document.querySelector("#question-input");
const messages = document.querySelector("#messages");
const sendButton = document.querySelector("#send-button");
const clearButton = document.querySelector("#clear-chat");
const typingIndicator = document.querySelector("#typing-indicator");
const suggestions = document.querySelector(".suggestions");

const welcomeMessage = `
  <div class="welcome-row">
    <div class="bot-avatar" aria-hidden="true">
      <svg viewBox="0 0 24 24" fill="none">
        <path d="M12 3.5v2M5.8 7.2 4.4 5.8M18.2 7.2l1.4-1.4M4 12h16M6.5 12v5.2A2.8 2.8 0 0 0 9.3 20h5.4a2.8 2.8 0 0 0 2.8-2.8V12M9 15.5h.01M15 15.5h.01" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
    </div>
    <div class="message bot-message">
      <p>Hi there! 👋 I’m your GEHU FAQ assistant. Ask me about admissions, fees, courses, exams, scholarships, or the Dehradun, Bhimtal, and Haldwani campuses.</p>
      <span class="message-time">Just now</span>
    </div>
  </div>
`;

function currentTime() {
  return new Intl.DateTimeFormat([], { hour: "numeric", minute: "2-digit" }).format(new Date());
}

function scrollToLatest() {
  messages.scrollTop = messages.scrollHeight;
}

function addMessage(text, sender, matchedQuestion) {
  const row = document.createElement("div");
  row.className = sender === "user" ? "user-row" : "welcome-row";

  if (sender === "bot") {
    const avatar = document.createElement("div");
    avatar.className = "bot-avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = "✦";
    row.append(avatar);
  }

  const bubble = document.createElement("div");
  bubble.className = `message ${sender === "user" ? "user-message" : "bot-message"}`;

  const body = document.createElement("p");
  body.textContent = text;
  bubble.append(body);

  if (matchedQuestion) {
    const match = document.createElement("span");
    match.className = "match-label";
    match.textContent = `Closest FAQ: ${matchedQuestion}`;
    bubble.append(match);
  }

  const time = document.createElement("span");
  time.className = "message-time";
  time.textContent = currentTime();
  bubble.append(time);
  row.append(bubble);
  messages.insertBefore(row, typingIndicator);
  scrollToLatest();
}

async function askQuestion(question) {
  addMessage(question, "user");
  input.value = "";
  sendButton.disabled = true;
  typingIndicator.hidden = false;
  scrollToLatest();

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || "Your message could not be processed.");
    }

    addMessage(data.answer, "bot", data.matched_question);
  } catch (error) {
    addMessage(
      error.message || "Unable to reach the assistant. Please try again.",
      "bot",
    );
  } finally {
    typingIndicator.hidden = true;
    sendButton.disabled = false;
    input.focus();
    scrollToLatest();
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = input.value.trim();
  if (!question || sendButton.disabled) return;
  askQuestion(question);
});

suggestions.addEventListener("click", (event) => {
  const button = event.target.closest("[data-question]");
  if (button && !sendButton.disabled) {
    askQuestion(button.dataset.question);
  }
});

clearButton.addEventListener("click", () => {
  messages.querySelectorAll(".welcome-row, .user-row").forEach((message) => message.remove());
  messages.insertAdjacentHTML("afterbegin", welcomeMessage);
  suggestions.hidden = false;
  typingIndicator.hidden = true;
  input.value = "";
  sendButton.disabled = false;
  input.focus();
  scrollToLatest();
});
