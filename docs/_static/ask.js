// A copy of pybamm.org's assets/js/ask.js: change both together.

// Use the same chat frame and focus/close messages as the Ionworks widget.
// Keeping the frame mounted preserves the conversation while reading the page.
(() => {
  const panel = document.querySelector("#ask-panel");
  if (!panel?.showModal) return;

  const frame = panel.querySelector("iframe");
  const status = panel.querySelector('[role="status"]');
  const standalone = panel.querySelector(".ask-standalone");
  const url = new URL(standalone.href);
  for (const question of JSON.parse(frame.dataset.questions) ?? []) {
    url.searchParams.append("s", question);
  }
  standalone.href = url.href;
  let unreachable = false;

  function focusChat() {
    if (!panel.open || unreachable) return;
    frame.focus();
    frame.contentWindow.postMessage(
      { type: "ionworks-experts:focus" },
      url.origin,
    );
  }

  frame.addEventListener("load", () => {
    if (!frame.hasAttribute("src") || unreachable) return;
    status.hidden = true;
    focusChat();
  });

  // A blocked or failing frame still fires "load", and Escape inside it cannot close the dialog.
  // Ask the host whether this chat is available, as the Ionworks widget does.
  function loadChat() {
    frame.src = url.href;
    const available = new URL("embed.json", url);
    available.search = new URLSearchParams({ to: url.searchParams.get("to") });
    fetch(available)
      .then((response) => {
        if (!response.ok) throw new Error(response.statusText);
      })
      .catch(() => {
        unreachable = true;
        frame.hidden = true;
        status.hidden = false;
        status.textContent = "The chat could not load here. Open it in another tab instead.";
        if (panel.open) standalone.focus();
      });
  }

  function openChat(event) {
    // Preserve opening a link in a new tab and the direct link without JS.
    if (event.ctrlKey || event.metaKey || event.altKey || event.shiftKey)
      return;
    event.preventDefault();
    panel.showModal();
    if (frame.hasAttribute("src")) focusChat();
    else loadChat();
  }

  // The docs render the launcher twice, in their header and menu, so it is found by class
  const launcher = document.querySelector(".ask-launch");
  for (const link of document.links) {
    if (link.href !== launcher.href) continue;
    link.setAttribute("aria-haspopup", "dialog");
    link.setAttribute("aria-controls", panel.id);
    link.addEventListener("click", openChat);
  }

  window.addEventListener("message", (event) => {
    if (
      panel.open &&
      event.origin === url.origin &&
      event.source === frame.contentWindow &&
      event.data?.type === "ionworks-experts:close"
    )
      panel.close();
  });
  panel.addEventListener("click", (event) => {
    if (event.target === panel) panel.close();
  });
})();
