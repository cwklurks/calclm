/* The two filmed runs the calculator replays. The seeds, token counts, times, labels and shown values
   come from the recordings. `opening` is what the calculator supplies for Cylinder volume.
   `written` is what the model wrote, taken from the program saved on the calculator. */
window.CALCLM_RUNS = {
  opening: ["ClrHome", "\n", "Disp ", "\"", ..."CYLINDER VOLUME", "\"", ",", "\"",
    ..."RADIUS R, HEIGHT H", "\"", "\n", "Prompt ", "R", ",", "H", "\n"],
  81: { read: 59, total: 95.5, label: "VOLUME IS:", shown: "37.69911184", right: true,
    written: ["π", "R", "²", "H", "→", "V", "\n", "Disp ", "\"", "V", "O", "L", "U", "M", "E", " ", "I", "S", ":", "\"", ",", "V", "\n", "Pause "] },
  151: { read: 59, total: 111, label: "VOLUME IS", shown: "12.56637061", right: false,
    written: ["π", "R", "²", "→", "A", "\n", "(", "π", "R", "²", "H", ")", "/", "3", "→", "V", "\n", "Disp ", "\"", "V", "O", "L", "U", "M", "E", " ", "I", "S", "\"", ",", "V", "\n", "Pause ", "\n", "Stop"] },
};
