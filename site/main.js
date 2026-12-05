const copy = document.querySelector("[data-copy]");
const status = document.querySelector("#copy-status");

if (copy && status && navigator.clipboard) {
  const commands = document.getElementById(copy.dataset.copy);
  if (commands) {
    copy.hidden = false;
    copy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(commands.textContent);
        status.textContent = "Commands copied.";
        copy.textContent = "Copied";
      } catch {
        const selection = window.getSelection();
        const range = document.createRange();
        range.selectNodeContents(commands);
        commands.focus();
        selection.removeAllRanges();
        selection.addRange(range);
        copy.textContent = "Commands selected";
        status.textContent = "Commands selected. Use your copy shortcut.";
      }
    });
  }
}
