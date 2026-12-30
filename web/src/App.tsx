import { useEffect, useState, type ComponentType } from "react";
import { AtlasPage } from "./pages/Atlas.tsx";
import { ElementaryPage } from "./pages/Elementary.tsx";
import { Home } from "./pages/Home.tsx";
import { InferencePage } from "./pages/Inference.tsx";
import { LeniaPage } from "./pages/Lenia.tsx";
import { LifePage } from "./pages/Life.tsx";
import { NcaPage } from "./pages/Nca.tsx";
import { StudiesPage } from "./pages/Studies.tsx";

export interface PageProps {
  query: URLSearchParams;
}

export const PAGES: { path: string; nav: string; component: ComponentType<PageProps> }[] = [
  { path: "", nav: "Overview", component: Home },
  { path: "life", nav: "2D Life", component: LifePage },
  { path: "eca", nav: "1D", component: ElementaryPage },
  { path: "atlas", nav: "Atlas", component: AtlasPage },
  { path: "nca", nav: "Neural CA", component: NcaPage },
  { path: "infer", nav: "Infer", component: InferencePage },
  { path: "lenia", nav: "Lenia", component: LeniaPage },
  { path: "studies", nav: "Studies", component: StudiesPage },
];

// Hash routing keeps the site static: every page is served by index.html.
function parseHash(hash: string) {
  const [path = "", query = ""] = hash.replace(/^#\/?/, "").split("?");
  return { path, query: new URLSearchParams(query) };
}

export function App() {
  const [route, setRoute] = useState(() => parseHash(location.hash));
  useEffect(() => {
    const onChange = () => {
      setRoute(parseHash(location.hash));
      scrollTo(0, 0);
    };
    addEventListener("hashchange", onChange);
    return () => removeEventListener("hashchange", onChange);
  }, []);
  const page = PAGES.find((p) => p.path === route.path);
  useEffect(() => {
    document.title = page?.path ? `${page.nav} · cellauto` : "cellauto: from hand-written rules to learned rules";
    document.querySelector('nav [aria-current="page"]')?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [page]);
  const Page = page?.component;
  return (
    <>
      <nav aria-label="Pages">
        <a className="brand" href="#/">cellauto</a>
        <ul>
          {PAGES.map((p) => (
            <li key={p.path}>
              <a href={`#/${p.path}`} aria-current={p === page ? "page" : undefined}>{p.nav}</a>
            </li>
          ))}
        </ul>
      </nav>
      <main>
        {Page ? (
          <Page key={`${route.path}?${route.query}`} query={route.query} />
        ) : (
          <p className="status">Page not found. <a href="#/">Back to the overview.</a></p>
        )}
      </main>
    </>
  );
}
