// Filters the examples gallery by its text and by section, and keeps the filter in the
// address (?q=thermal&topic=degradation) so a filtered view can be shared.
(() => {
  const slot = document.querySelector(".gallery-filter-slot");
  if (!slot) return;

  const sections = [...document.querySelectorAll("section.gallery-section")].map((node) => {
    const heading = node.querySelector("h2").cloneNode(true);
    heading.querySelector(".headerlink")?.remove();
    const cards = [...node.querySelectorAll(".gallery-card")].map((card) => ({
      node: card,
      text: [".gallery-title", ".gallery-summary"]
        .map((selector) => card.querySelector(selector)?.textContent ?? "")
        .join(" ")
        .toLowerCase(),
    }));
    return { node, id: node.id, title: heading.textContent.trim(), cards };
  });
  const total = sections.reduce((sum, section) => sum + section.cards.length, 0);

  slot.className = "gallery-filter";
  slot.innerHTML = `
    <div class="gallery-search" role="search">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"
           stroke-linecap="round" aria-hidden="true">
        <circle cx="11" cy="11" r="7"></circle><path d="m20 20-3.5-3.5"></path>
      </svg>
      <input type="search" placeholder="Filter ${total} examples" aria-label="Filter examples"
             autocomplete="off" spellcheck="false">
    </div>
    <div class="gallery-topics" role="group" aria-label="Topics"></div>
    <p class="gallery-status" aria-live="polite"></p>`;
  const input = slot.querySelector("input");
  const topics = slot.querySelector(".gallery-topics");
  const status = slot.querySelector(".gallery-status");

  const topicButton = (id, title, count) => {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.topic = id;
    button.append(title);
    const number = document.createElement("span");
    number.className = "count";
    number.textContent = count;
    button.append(number);
    topics.append(button);
  };
  topicButton("", "All", total);
  sections.forEach((section) => topicButton(section.id, section.title, section.cards.length));

  const params = new URLSearchParams(window.location.search);
  let topic = sections.some((section) => section.id === params.get("topic"))
    ? params.get("topic")
    : "";
  input.value = params.get("q") ?? "";

  const apply = () => {
    const words = input.value.toLowerCase().split(/\s+/).filter(Boolean);
    let shown = 0;
    for (const section of sections) {
      let visible = 0;
      for (const card of section.cards) {
        const match =
          (!topic || topic === section.id) && words.every((word) => card.text.includes(word));
        card.node.hidden = !match;
        visible += match;
      }
      section.node.hidden = visible === 0;
      shown += visible;
    }
    for (const button of topics.children) {
      button.setAttribute("aria-pressed", String(button.dataset.topic === topic));
    }

    status.replaceChildren();
    if (shown === 0) {
      status.append("No examples match. ");
      const clear = document.createElement("button");
      clear.type = "button";
      clear.textContent = "Show them all";
      clear.addEventListener("click", () => {
        input.value = "";
        topic = "";
        apply();
        input.focus();
      });
      status.append(clear);
    } else if (shown < total) {
      status.append(`Showing ${shown} of ${total} examples`);
    }

    const url = new URL(window.location.href);
    url.searchParams.delete("q");
    url.searchParams.delete("topic");
    if (input.value.trim()) url.searchParams.set("q", input.value.trim());
    if (topic) url.searchParams.set("topic", topic);
    history.replaceState(history.state, "", url);
  };

  input.addEventListener("input", apply);
  topics.addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    // Choosing the topic already shown goes back to all of them
    topic = button.dataset.topic === topic ? "" : button.dataset.topic;
    apply();
  });
  apply();
})();
