// On narrow screens wide tables are shown as stacked cards: each cell carries
// its column heading in data-label, and CSS (see .stack-table) prints it.
export function stackTables(root = document) {
  for (const table of root.querySelectorAll("table")) {
    const heads = [...table.querySelectorAll("thead th")].map((th) => th.textContent.trim());
    if (heads.length < 3) continue;
    table.classList.add("stack-table");
    for (const row of table.querySelectorAll("tbody tr")) {
      [...row.children].forEach((cell, i) => {
        if (!heads[i] || cell.hasAttribute("colspan") || cell.dataset.label) return;
        cell.dataset.label = heads[i];
        // one wrapper so the label and the value sit side by side in the card
        const box = document.createElement("div");
        box.className = "cell-v";
        box.append(...cell.childNodes);
        cell.appendChild(box);
        // prose cells read better with the heading above and the text left-aligned
        if (box.textContent.trim().length > 45) cell.classList.add("long-cell");
      });
    }
  }
}
