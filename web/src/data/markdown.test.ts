import { createElement, Fragment } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { renderMarkdown } from "./markdown.tsx";

const html = (source: string) => renderToStaticMarkup(createElement(Fragment, null, renderMarkdown(source)));

describe("content Markdown", () => {
  it("drops front matter and renders headings and emphasis", () => {
    expect(html("---\ntitle: T\n---\n## A *b*\n\n**c** d")).toBe("<h3>A <em>b</em></h3><p><strong>c</strong> d</p>");
  });
  it("renders lists, including wrapped items and emphasis inside them", () => {
    expect(html("- **One** item\n  continued\n- two")).toBe(
      "<ul><li><strong>One</strong> item continued</li><li>two</li></ul>",
    );
    expect(html("1. a\n2. b")).toBe("<ol><li>a</li><li>b</li></ol>");
  });
  it("links only web and in-page targets", () => {
    expect(html("[a](https://example.org) [b](docs/x.md) [c](javascript:alert(1))")).not.toMatch(/docs|javascript:alert\(1\)"/);
    expect(html("[a](#/life)")).toBe('<p><a href="#/life">a</a></p>');
  });
  it("renders tables", () => {
    expect(html("| a | b |\n|---|---|\n| 1 | 2 |")).toContain("<td>2</td>");
  });
});
