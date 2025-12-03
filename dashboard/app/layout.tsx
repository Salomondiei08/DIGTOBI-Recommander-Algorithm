import "./globals.css";
import React from "react";

export const metadata = {
  title: "DIGTOBI Dashboard",
  description: "Topic-aware recommender insights",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <div className="layout">{children}</div>
      </body>
    </html>
  );
}
