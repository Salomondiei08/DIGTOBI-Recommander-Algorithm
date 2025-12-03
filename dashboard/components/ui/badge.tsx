import * as React from "react";

type BadgeProps = React.HTMLAttributes<HTMLSpanElement> & {
  variant?: "outline" | "solid";
};

export const Badge: React.FC<BadgeProps> = ({ className = "", variant = "outline", ...props }) => {
  const base = {
    display: "inline-flex",
    alignItems: "center",
    gap: 6,
    padding: "6px 12px",
    borderRadius: 999,
    fontSize: 12,
    letterSpacing: 0.5,
    textTransform: "uppercase" as const,
  };
  const styles =
    variant === "solid"
      ? { background: "linear-gradient(90deg, var(--accent), var(--accent-2))", color: "#021007", border: "1px solid transparent" }
      : { background: "rgba(255,255,255,0.05)", color: "var(--muted)", border: "1px solid var(--border)" };
  return <span className={className} style={{ ...base, ...styles }} {...props} />;
};
