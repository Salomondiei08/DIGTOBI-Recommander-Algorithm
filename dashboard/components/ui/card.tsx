import * as React from "react";

type CardProps = React.HTMLAttributes<HTMLDivElement>;

export const Card = React.forwardRef<HTMLDivElement, CardProps>(function Card({ className = "", ...props }, ref) {
  return (
    <div
      ref={ref}
      className={className}
      style={{
        background: "#0d0f0d",
        borderRadius: 14,
        border: "1px solid rgba(31, 209, 130, 0.25)",
        boxShadow: "0 20px 50px rgba(0, 0, 0, 0.55), 0 0 0 1px rgba(255,255,255,0.03)",
        padding: 18,
      }}
      {...props}
    />
  );
});

export const CardHeader: React.FC<React.HTMLAttributes<HTMLDivElement>> = ({ className = "", ...props }) => (
  <div className={className} style={{ marginBottom: 10, ...props.style }} {...props} />
);

export const CardTitle: React.FC<React.HTMLAttributes<HTMLHeadingElement>> = ({ className = "", ...props }) => (
  <h3
    className={className}
    style={{ margin: 0, fontSize: 18, letterSpacing: 0.3, display: "flex", alignItems: "center", gap: 8, color: "#ffffff" }}
    {...props}
  />
);

export const CardContent: React.FC<React.HTMLAttributes<HTMLDivElement>> = ({ className = "", ...props }) => (
  <div className={className} {...props} />
);
