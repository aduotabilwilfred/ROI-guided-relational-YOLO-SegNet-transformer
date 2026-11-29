import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Bone Tumour Analysis · Research Workstation",
  description: "Local X-ray ROI analysis for the bone tumour research project. Experimental research use only.",
  robots: { index: false, follow: false },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
