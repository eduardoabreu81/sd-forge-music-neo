// The cards of the LoRAs in the Music tab. The page calls these from the HTML that ui.py writes.

/** Hands the name of a LoRA to a hidden box, which Gradio watches. The time makes the same card twice in a row a change. */
function forgeMusicSend(what, element) {
    const box = document.querySelector(`#forge_music_lora_${what} textarea`);
    box.value = `${element.closest('.forge-music-card').dataset.name}|${Date.now()}`;
    box.dispatchEvent(new Event('input', {bubbles: true}));
}

/** One sample at a time. */
function forgeMusicPlay(button) {
    const audio = button.nextElementSibling, start = audio.paused;
    for (const other of document.querySelectorAll('.forge-music-card audio')) {
        other.pause();
        other.previousElementSibling.textContent = '▶';
    }
    audio.onended = () => { button.textContent = '▶'; };
    if (start) {
        audio.play();
        button.textContent = '⏸';
    }
}

/** The cards of the LoRAs that are in the style. Done here: to draw them again would cut the sample that is playing. */
function forgeMusicMark(style) {
    const used = new Set([...(style || '').matchAll(/<lora:([^:>]+)/g)].map(m => m[1]));
    for (const card of document.querySelectorAll('.forge-music-card')) {
        card.classList.toggle('used', used.has(card.dataset.name));
    }
}
