// Renders the small Markdown subset used in content/*.md: headings, paragraphs, tables, emphasis.
import type { ReactNode } from "react";
import { loadDataset, useLoad } from "./load.ts";

function inline(text: string): ReactNode[] {
  return text.split(/(\*\*[^*]+\*\*|\*[^*]+\*)/).map((part, i) => {
    if (part.startsWith("**")) return <strong key={i}>{part.slice(2, -2)}</strong>;
    if (part.startsWith("*") && part.length > 2) return <em key={i}>{part.slice(1, -1)}</em>;
    return part;
  });
}

const cellsOf = (line: string) => line.replace(/^\||\|$/g, "").split("|").map((c) => c.trim());

export function renderMarkdown(source: string): ReactNode[] {
  const body = source.replace(/^---\n[\s\S]*?\n---\n/, "");
  return body
    .split(/\n{2,}/)
    .map((block) => block.trim())
    .filter(Boolean)
    .map((block, i) => {
      const heading = /^(#{1,4})\s+(.*)$/.exec(block);
      if (heading) return <h3 key={i}>{inline(heading[2]!)}</h3>;
      const lines = block.split("\n");
      if (lines.length > 1 && lines[0]!.startsWith("|") && /^\|[\s:|-]+\|$/.test(lines[1]!)) {
        return (
          <div className="table-scroll" key={i}>
            <table>
              <thead>
                <tr>{cellsOf(lines[0]!).map((c, j) => <th key={j}>{inline(c)}</th>)}</tr>
              </thead>
              <tbody>
                {lines.slice(2).map((line, k) => (
                  <tr key={k}>{cellsOf(line).map((c, j) => <td key={j}>{inline(c)}</td>)}</tr>
                ))}
              </tbody>
            </table>
          </div>
        );
      }
      return <p key={i}>{inline(block.replace(/\n/g, " "))}</p>;
    });
}

/** The explainer text for one page, from content/<slug>.md. */
export function Explainer({ slug, title = true }: { slug: string; title?: boolean }) {
  const text = useLoad(async () => (await loadDataset<string>(`content/${slug}`, "text")) ?? "", slug);
  if (text.state !== "ready" || !text.data) return null;
  const heading = /^title:\s*(.*)$/m.exec(text.data)?.[1];
  return (
    <article className="prose">
      {title && heading ? <h2>{heading}</h2> : null}
      {renderMarkdown(text.data)}
    </article>
  );
}
