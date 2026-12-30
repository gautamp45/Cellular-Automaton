// Renders the Markdown used in content/*.md: headings, paragraphs, lists, tables, emphasis and links.
import type { ReactNode } from "react";
import { loadDataset, useLoad } from "./load.ts";

function inline(text: string): ReactNode[] {
  return text.split(/(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[[^\]]+\]\([^)\s]+\))/).map((part, i) => {
    if (part.startsWith("**") && part.length > 4) return <strong key={i}>{inline(part.slice(2, -2))}</strong>;
    if (part.startsWith("`") && part.length > 2) return <code key={i}>{part.slice(1, -1)}</code>;
    const link = /^\[([^\]]+)\]\(([^)\s]+)\)$/.exec(part);
    // Only web and in-page links become anchors; repository-relative paths stay as text.
    if (link) return /^(https?:\/\/|#)/.test(link[2]!) ? <a key={i} href={link[2]}>{link[1]}</a> : link[1];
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
      const marker = /^(?:[-*]|\d+\.)\s+/;
      if (marker.test(lines[0]!)) {
        // A line without a marker continues the item above it.
        const items: string[] = [];
        for (const line of lines) {
          if (marker.test(line)) items.push(line.replace(marker, ""));
          else items[items.length - 1] += ` ${line.trim()}`;
        }
        const List = /^\d/.test(lines[0]!) ? "ol" : "ul";
        return <List key={i}>{items.map((item, j) => <li key={j}>{inline(item)}</li>)}</List>;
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
