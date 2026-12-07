/** Stylized waveform for the prepared example. Heights are illustrative, not audio data. */
const amplitudes = [
  4, 7, 11, 5, 9, 18, 34, 22, 43, 56, 37, 62, 89, 49, 68, 40, 29, 49, 26, 38, 18, 10,
  7, 12, 5, 3, 6, 14, 21, 30, 53, 42, 78, 96, 69, 44, 58, 35, 32, 19, 27, 15, 8, 5,
  11, 25, 17, 49, 62, 81, 43, 71, 54, 28, 49, 33, 65, 42, 78, 95, 51, 58, 31, 46, 21,
  15, 8, 3, 7, 13, 29, 25, 40, 57, 46, 68, 33, 49, 32, 23, 15, 9, 12, 4, 7, 3,
];

export function Signal() {
  return (
    <div className="signal" aria-hidden="true">
      <div className="signal-bars">
        {amplitudes.map((height, index) => (
          <i key={index} style={{ height: height + "%" }} />
        ))}
      </div>
      <div className="signal-selection" />
    </div>
  );
}

export function VoiceArt() {
  return (
    <figure className="voice-art">
      <figcaption>
        <span>Sample transcript</span>
        <span>1.62 s</span>
      </figcaption>
      <Signal />
      <p>
        <span lang="ta">எனக்கு</span> Metformin <mark>500 mg</mark> <span lang="ta">வேணும்</span>
      </p>
      <div className="signal-note">Check the dosage</div>
    </figure>
  );
}
