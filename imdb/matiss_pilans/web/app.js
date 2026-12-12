"use strict";

const samples = {
    positive: "The performances were wonderful. I loved the quiet humor and the ending stayed with me for days.",
    negative: "The dialogue was painfully bad, the story made no sense, and I would never watch it again.",
    mixed: "The actors were good, but the plot never came together and the final act felt rushed.",
};
const get = (id) => document.getElementById(id);
const form = get("review-form");
const review = get("review");
const submit = get("submit");
const notice = get("notice");
const percent = new Intl.NumberFormat("lv-LV", { style: "percent", maximumFractionDigits: 1 });

for (const button of form.querySelectorAll("[data-example]")) {
    button.addEventListener("click", () => {
        review.value = samples[button.dataset.example];
        review.focus();
        review.setSelectionRange(review.value.length, review.value.length);
    });
}

function render({ positive, signals }) {
    const confidence = Math.max(positive, 1 - positive);
    get("verdict").textContent = positive >= 0.5 ? "Pozitīva" : "Negatīva";
    get("confidence").textContent = "Modeļa pārliecība " + percent.format(confidence);
    get("bar").style.width = `${100 * confidence}%`;
    get("signals").replaceChildren(...signals.map(([term, value]) => {
        const chip = document.createElement("li");
        chip.className = value > 0 ? "positive" : "negative";
        chip.textContent = (value > 0 ? "+ " : "− ") + term;
        return chip;
    }));
    get("explanation").textContent = signals.length ? "+ norāda pozitīva, − negatīva vērtējuma virzienu." : "Modelis šajā tekstā neatpazina nevienu savas vārdnīcas pazīmi.";
    get("empty").hidden = true;
    get("prediction").hidden = false;
}

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (submit.disabled) return;
    notice.hidden = true;
    const text = review.value.trim();
    if (!text) {
        notice.textContent = "Ievadi atsauksmes tekstu.";
        notice.hidden = false;
        review.focus();
        return;
    }
    submit.disabled = true;
    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ review: text }),
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error);
        render(result);
    } catch (error) {
        notice.textContent = error instanceof Error && error.message !== "Failed to fetch" ? error.message : "Nav savienojuma ar modeli. Pārbaudi, vai programma darbojas.";
        notice.hidden = false;
    } finally {
        submit.disabled = false;
    }
});
