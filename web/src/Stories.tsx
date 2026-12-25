import "./stories.css";
import { useState, type KeyboardEvent } from "react";
import { DevicePlate } from "./components/DevicePlate";
import demos from "./demos.json";
import data from "./stories.json";

const devices = [
  {
    key: "K111386", kind: "Infusion pump", name: "Medfusion 4000", brand: "Smiths Medical",
    words: ["Alarm", "Battery", "Sensor"], first: "10019735",
    summary: "The primary audible alarm was one of eight issues listed in the recall. The notice also described problems with battery alarms and infusion timing.",
  },
  {
    key: "K083526", kind: "Ventilator", name: "Trilogy 100", brand: "Philips",
    words: ["Foam", "Alarm", "Pressure"], first: "12954976",
    summary: "The recall described replacement foam that could come loose and block the air inlet, reducing airflow or pressure.",
  },
  {
    key: "K181407", kind: "X-ray system", name: "Artis Zeego", brand: "Siemens",
    words: ["Collision", "Image", "Table"], first: "9488505",
    summary: "The recall described a problem with collision protection. Losing room configuration settings could leave the system unable to avoid fixed objects.",
  },
].map(device => ({
  ...device, ...data[device.key as keyof typeof data],
  demo: demos.find(item => item.scope.k_number === device.key)!,
}));

const day = (date: string) => new Date(date + "T12:00:00").toLocaleDateString("en-GB",
  { day: "numeric", month: "short", year: "numeric" });
const pattern = (word: string) => new RegExp(word === "Battery" ? "batter(?:y|ies)" : word, "i");

const nextMonth = (month: string) => {
  const [year, number] = month.split("-").map(Number);
  return number < 12 ? `${year}-${String(number + 1).padStart(2, "0")}` : `${year + 1}-01`;
};

function Excerpt({ raw, word }: { raw: string; word: string }) {
  const text = raw.toLowerCase().replace(/(^|[.!?] )([a-z])/g, m => m.toUpperCase())
    .replace(/medfusion|smiths|medical|philips|siemens|trilogy|artis|zeego/gi,
      m => m[0].toUpperCase() + m.slice(1));
  const hit = word ? pattern(word).exec(text) : null;
  const start = hit && hit.index > 155 ? text.lastIndexOf(" ", hit.index - 90) + 1 : 0;
  const end = text.length > start + 275
    ? Math.max(start + 180, text.lastIndexOf(" ", start + 230)) : text.length;
  return <blockquote>“{start > 0 && "… "}
    {hit ? <>{text.slice(start, hit.index)}<mark>{hit[0]}</mark>
      {text.slice(hit.index + hit[0].length, end)}</> : text.slice(start, end)}
    {end < text.length && "…"}”</blockquote>;
}

function CaseStudy({ device, advance }: { device: typeof devices[number]; advance: () => void }) {
  const { demo, rows } = device;
  const [topic, setTopic] = useState(device.words[0]);
  const [selected, setSelected] = useState(device.first);
  const [revealed, setRevealed] = useState(false);
  const filters = [...device.words, ""].map(word => ({
    word, matches: word ? rows.filter(row => pattern(word).test(row.text)) : rows,
  }));
  const pool = filters.find(filter => filter.word === topic)!.matches;
  const index = pool.findIndex(row => row.id === selected);
  const report = pool[index];
  const months = rows.map(row => row.date.slice(0, 7)).sort();
  const groups = new Map<string, typeof rows>();
  // Walk every month, so a gap in the sample shows as an empty month instead of disappearing.
  for (let month = months[0]; month <= months[months.length - 1]; month = nextMonth(month))
    groups.set(month, rows.filter(row => row.date.startsWith(month)));
  const slots: {month: string; end: string; entries: typeof rows}[] = [];
  for (const [month, entries] of groups) {
    const last = slots[slots.length - 1];
    if (!entries.length && last && !last.entries.length) last.end = month;
    else slots.push({month, end: month, entries});
  }
  const step = Math.min(21, 88 / Math.sqrt(Math.max(...Array.from(groups.values(), g => g.length))));
  const recall = demo.jumpContext;
  // The dots are one tab stop. Arrow keys walk the reports that match the selected term.
  const moveBetweenDots = (event: KeyboardEvent<HTMLDivElement>) => {
    const target = {
      ArrowRight: index + 1, ArrowDown: index + 1, ArrowLeft: index - 1, ArrowUp: index - 1,
      Home: 0, End: pool.length - 1,
    }[event.key];
    if (target === undefined) return;
    event.preventDefault();
    const next = pool[Math.min(Math.max(target, 0), pool.length - 1)].id;
    setSelected(next);
    event.currentTarget.querySelector<SVGElement>(`[data-report="${next}"]`)?.focus();
  };
  return <>
    <div id="intro"><b>{device.brand} · {device.name}</b> &nbsp; {rows.length} reports in this sample. Each dot opens a report.</div>
    <span className="method">Date filtering</span>
    <div id="filters">{filters.map(({word, matches}) =>
      <button key={word} aria-pressed={topic === word} disabled={!matches.length} onClick={() => {
        setTopic(word);
        if (!matches.includes(report)) setSelected(matches[0].id);
      }}>{word || "All"} · {matches.length}</button>)}</div>
    <div id="plot" className={demo.productCode} role="group" onKeyDown={moveBetweenDots}
      aria-label="Reports by month. Use the arrow keys to move between matching reports.">
      {slots.map(({month, end, entries}) => {
        if (!entries.length) return <figure key={month} className="empty-month">
          <figcaption>{month}{month !== end && ` to ${end}`} · no reports in sample</figcaption>
        </figure>;
        return <figure key={month}>
          <svg viewBox="0 0 104 100">
            {entries.map((row, j) => {
              const angle = j * 2.4, radius = .55 * step * Math.sqrt(j);
              const match = pool.includes(row);
              return <circle key={row.id} cx={52 + radius * Math.cos(angle)}
                cy={50 + radius * Math.sin(angle)} r={step * .42}
                fill={match ? "#2368c9" : "#d6e0eb"}
                stroke={row.id === selected ? "#081a36" : "none"} strokeWidth="2.6"
                role="button" data-report={row.id} tabIndex={row.id === selected ? 0 : -1}
                aria-pressed={row.id === selected}
                aria-label={`${day(row.date)}, report ${row.id}`}
                onClick={() => {
                  if (!match) setTopic("");
                  setSelected(row.id);
                }}>
                <title>{day(row.date)} · #{row.id}</title>
              </circle>;
            })}
          </svg>
          <figcaption>{new Date(month + "-01T12:00:00").toLocaleDateString("en-GB", {month: "short", year: "numeric"})}
          </figcaption>
        </figure>;
      })}
    </div>
    <span className="method">{topic ? "Keyword matching" : "Monthly grouping"}</span>
    <article id="report" aria-live="polite">
      <div className="line"><small>{day(report.date)} · FDA #{report.id}</small>
        <button className="pill" onClick={() => setSelected(pool[(index + 1) % pool.length].id)}>Next report →</button>
      </div>
      <Excerpt raw={report.text} word={topic} />
      <details key={selected}><summary>Original report text</summary><p>{report.text}</p></details>
    </article>
    <span className="method">Text extraction</span>
    <footer>
      <button className="action" aria-expanded={revealed} onClick={() => {
        setRevealed(!revealed);
        if (!revealed) requestAnimationFrame(() => document.getElementById("later")?.scrollIntoView({block:"nearest"}));
      }}>{revealed ? "Hide recall ↑" : "What happened next? →"}</button>
      <small>Reports received before {day(demo.asOfDate)}</small>
    </footer>
    {revealed && <section id="later">
      <small>{day(recall.initiationDate)} · FDA recall {recall.recallNumber}</small>
      <h2>One month after the cutoff</h2>
      <p>{device.summary}</p>
      <p>Similar wording alone cannot establish that an earlier report was related to this recall.</p>
      <details><summary>Read the FDA recall reason</summary><p>{device.reason}</p></details>
      <span className="method">Recall lookup</span>
      <footer><button className="pill" onClick={advance}>Explore another device →</button></footer>
    </section>}
    <footer><a className="workbench" href={`?device=${device.key}&as_of=${demo.asOfDate}`}>Open in workbench ↗</a>
      <a className="workbench" href="?workbench">Search all devices ↗</a></footer>
  </>;
}

export function Stories() {
  const [active, setActive] = useState(0);
  const [labels, setLabels] = useState(true);
  const [about, setAbout] = useState(false);
  return <main className={labels ? "" : "simple"}>
    <header><span>MAUDE Vigilance</span>
      <button id="methods" aria-pressed={labels} onClick={() => setLabels(!labels)}>Feature labels</button>
      <button aria-expanded={about} onClick={() => setAbout(!about)}>About ⓘ</button>
    </header>
    {about && <div id="about"><p>These public FDA reports share a clearance number, which can cover several models.
      The sample was gathered around recalled devices, so these counts are not FDA totals. Blue dots match the selected term, including denials.
      Excerpt capitalization is adjusted. Reports alone cannot establish cause or measure risk.</p></div>}
    <h1>Before the recall</h1>
    <p>Pick a device to explore what people reported before it was recalled.</p>
    <nav aria-label="Choose a device">{devices.map((device, i) =>
      <button key={device.key} aria-pressed={i === active} onClick={() => setActive(i)}>
        <DevicePlate code={device.demo.productCode} /><b>{device.kind}</b><small>{device.name}</small>
      </button>)}</nav>
    <CaseStudy key={active} device={devices[active]} advance={() => {
      setActive((active + 1) % devices.length);
      document.querySelector("nav")?.scrollIntoView({block:"nearest"});
    }} />
  </main>;
}
