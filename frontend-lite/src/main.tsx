import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./globals.css";
import { ThemeProvider } from "@/lib/theme";
import { StudioClient } from "@/components/studio-client";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ThemeProvider>
      <StudioClient />
    </ThemeProvider>
  </StrictMode>,
);
