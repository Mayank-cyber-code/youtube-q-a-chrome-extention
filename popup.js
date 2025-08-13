const API_BASE_URL = "https://youtube-chatbot-307433217822.asia-south1.run.app";

const loginBtn = document.getElementById("login-button");
const logoutBtn = document.getElementById("logout-button");
const askBtn = document.getElementById("ask-button");
const youtubeUrlInput = document.getElementById("youtube-url");
const questionInput = document.getElementById("question");
const answerDiv = document.getElementById("answer");

// Enable or disable Ask button based on inputs and login status
function updateAskButton() {
  const enabled =
    youtubeUrlInput.value.trim() &&
    questionInput.value.trim() &&
    loginBtn.disabled === true;
  askBtn.disabled = !enabled;
}

// Auto-load YouTube URL from active tab
function loadYouTubeUrlFromActiveTab() {
  chrome.tabs.query({ active: true, currentWindow: true }, function (tabs) {
    if (!tabs || tabs.length === 0) return;
    const url = tabs[0].url || "";
    if (url.includes("youtube.com/watch?v=") || url.includes("youtu.be/")) {
      youtubeUrlInput.value = url;
      updateAskButton();
    }
  });
}

// Check authentication state
function checkAuth() {
  fetch(`${API_BASE_URL}/check-auth`, { credentials: "include" })
    .then(res => res.json())
    .then(data => {
      if (data.authenticated) {
        loginBtn.disabled = true;
        logoutBtn.disabled = false;
        updateAskButton();
      } else {
        loginBtn.disabled = false;
        logoutBtn.disabled = true;
        askBtn.disabled = true;
      }
    })
    .catch(err => console.error("Auth check error:", err));
}

// Google OAuth login flow
loginBtn.addEventListener("click", () => {
  const clientId =
    "307433217822-7gknao3kdka2226vt6car5bjk86is7su.apps.googleusercontent.com"; // Your actual Client ID

  const authUrl =
    "https://accounts.google.com/o/oauth2/v2/auth" +
    "?client_id=" + clientId +
    "&response_type=code" +
    "&redirect_uri=" + encodeURIComponent(chrome.identity.getRedirectURL()) +
    "&scope=" + encodeURIComponent("https://www.googleapis.com/auth/youtube.force-ssl") +
    "&access_type=offline" +
    "&prompt=consent";

  chrome.identity.launchWebAuthFlow(
    { url: authUrl, interactive: true },
    (redirectUrl) => {
      if (chrome.runtime.lastError || !redirectUrl) {
        console.error("Auth failed:", chrome.runtime.lastError);
        alert("Authentication failed");
        return;
      }
      const code = new URL(redirectUrl).searchParams.get("code");
      if (code) {
        fetch(`${API_BASE_URL}/exchange-code`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          credentials: "include",
          body: JSON.stringify({ code }),
        })
          .then(res => res.json())
          .then(data => {
            if (data && data.success) {
              alert("✅ Login successful!");
              checkAuth();
            } else {
              alert("❌ Login failed");
            }
          })
          .catch(err => console.error("Exchange error:", err));
      }
    }
  );
});

// Logout handler
logoutBtn.addEventListener("click", () => {
  fetch(`${API_BASE_URL}/logout`, {
    method: "POST",
    credentials: "include",
  })
    .then(() => {
      alert("Logged out");
      checkAuth();
      answerDiv.textContent = "";
    })
    .catch(err => console.error("Logout error:", err));
});

// Ask question handler
askBtn.addEventListener("click", () => {
  const video_url = youtubeUrlInput.value.trim();
  const question = questionInput.value.trim();
  if (!video_url || !question) {
    alert("Please enter YouTube URL and question.");
    return;
  }
  answerDiv.textContent = "Loading...";

  fetch(`${API_BASE_URL}/api/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    credentials: "include",
    body: JSON.stringify({ video_url, question, session_id: "default" }),
  })
    .then(res => res.json())
    .then(data => {
      answerDiv.textContent = data.answer || "No answer found.";
    })
    .catch(err => {
      console.error("Ask error:", err);
      answerDiv.textContent = "❌ " + err.message;
    });
});

// Watch input fields changes
youtubeUrlInput.addEventListener("input", updateAskButton);
questionInput.addEventListener("input", updateAskButton);

// Initialize on popup load
document.addEventListener("DOMContentLoaded", () => {
  loadYouTubeUrlFromActiveTab();
  checkAuth();
});
