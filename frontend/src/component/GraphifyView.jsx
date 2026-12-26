import React, {
  useEffect,
  useState,
  useRef,
  useMemo,
  useCallback,
} from "react";
import dynamic from "next/dynamic";
import { fetchGraphData } from "../utils/herbApi";

// Wrapper so Next.js dynamic import cleanly forwards the graph ref
const ForceGraph2D = dynamic(
  () =>
    import("react-force-graph-2d").then((mod) => {
      const FG = mod.default;
      return function ForceGraphWrapper({ graphRef, ...props }) {
        return <FG ref={graphRef} {...props} />;
      };
    }),
  { ssr: false },
);

export default function GraphifyView({ telemetry }) {
  const [graphData, setGraphData] = useState({ nodes: [], links: [] });
  const [hoveredNode, setHoveredNode] = useState(null);
  const [selectedNode, setSelectedNode] = useState(null);
  const [summaries, setSummaries] = useState({});
  const containerRef = useRef(null);
  const fgRef = useRef(null);
  const [dimensions, setDimensions] = useState({ width: 700, height: 440 });

  useEffect(() => {
    if (!telemetry || telemetry.length === 0) return;

    async function loadGraph() {
      const data = await fetchGraphData();
      if (!data || !data.plants) return;

      setSummaries(data.summaries || {});

      const nodesMap = new Map();
      const links = [];

      nodesMap.set("User Session", {
        id: "User Session",
        group: 0,
        role: "Active Session",
        val: 7,
        color: "#38bdf8",
      });

      data.plants.forEach((plant) => {
        if (plant.toLowerCase().includes("anomaly")) return;
        nodesMap.set(plant, {
          id: plant,
          group: 1,
          role: "Scanned Substance",
          val: 6,
          color: "#34d399",
        });
        links.push({ source: "User Session", target: plant, name: "detected" });
      });

      if (data.relationships) {
        data.relationships.forEach((rel) => {
          if (!rel?.source || !rel?.target) return;
          if (!nodesMap.has(rel.source)) {
            nodesMap.set(rel.source, {
              id: rel.source,
              group: 1,
              role: "Scanned Substance",
              val: 5.5,
              color: "#34d399",
            });
          }
          if (!nodesMap.has(rel.target)) {
            nodesMap.set(rel.target, {
              id: rel.target,
              group: 2,
              role: "Compound / Effect",
              val: 4,
              color: "#fbbf24",
            });
          }
          links.push({
            source: rel.source,
            target: rel.target,
            name: rel.label || "linked",
          });
        });
      }

      setGraphData({ nodes: Array.from(nodesMap.values()), links });
    }

    loadGraph();
  }, [telemetry]);

  // Responsive container sizing (works on both desktop & iPhone)
  useEffect(() => {
    if (!containerRef.current) return;
    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.floor(entry.contentRect.width);
        if (w > 0) setDimensions({ width: w, height: 440 });
      }
    });
    observer.observe(containerRef.current);
    return () => observer.disconnect();
  }, []);

  // Spread nodes out so labels never pile on top of each other
  useEffect(() => {
    if (!fgRef.current || graphData.nodes.length === 0) return;
    const charge = fgRef.current.d3Force("charge");
    if (charge) charge.strength(-280);
    const linkForce = fgRef.current.d3Force("link");
    if (linkForce) linkForce.distance(85);
    fgRef.current.d3ReheatSimulation();
  }, [graphData]);

  const activeNode = hoveredNode || selectedNode;

  const highlightNeighbors = useMemo(() => {
    const set = new Set();
    if (!activeNode) return set;
    set.add(activeNode.id);
    graphData.links.forEach((link) => {
      const s = typeof link.source === "object" ? link.source.id : link.source;
      const t = typeof link.target === "object" ? link.target.id : link.target;
      if (s === activeNode.id) set.add(t);
      if (t === activeNode.id) set.add(s);
    });
    return set;
  }, [activeNode, graphData.links]);

  const activeConnections = useMemo(() => {
    if (!activeNode) return [];
    return graphData.links
      .map((link) => {
        const s =
          typeof link.source === "object" ? link.source.id : link.source;
        const t =
          typeof link.target === "object" ? link.target.id : link.target;
        if (s === activeNode.id && t !== "User Session") {
          return `${link.name} → ${t}`;
        }
        if (t === activeNode.id && s !== "User Session") {
          return `${s} → ${link.name}`;
        }
        return null;
      })
      .filter(Boolean);
  }, [activeNode, graphData.links]);

  const handleNodeClick = useCallback((node) => {
    setSelectedNode((prev) => (prev?.id === node.id ? null : node));
    if (fgRef.current) {
      fgRef.current.centerAt(node.x, node.y, 600);
      fgRef.current.zoom(2.2, 600);
    }
  }, []);

  const handleResetView = () => {
    setSelectedNode(null);
    if (fgRef.current) {
      fgRef.current.zoomToFit(500, 50);
    }
  };

  if (!telemetry || telemetry.length === 0) return null;

  return (
    <div
      ref={containerRef}
      style={{
        height: "440px",
        width: "100%",
        border: "4px solid #064e3b",
        borderRadius: "10px",
        marginTop: "22px",
        position: "relative",
        overflow: "hidden",
        backgroundColor: "#020617",
        backgroundImage:
          "radial-gradient(rgba(52, 211, 153, 0.16) 1px, transparent 1px), radial-gradient(circle at 50% 45%, #064e3b 0%, #022c22 48%, #020617 100%)",
        backgroundSize: "26px 26px, 100% 100%",
        boxShadow: "6px 6px 0px #064e3b, inset 0 0 40px rgba(0, 0, 0, 0.7)",
      }}
    >
      {/* Top Bar: Title + Legend + Reset Button */}
      <div
        style={{
          padding: "8px 14px",
          backgroundColor: "rgba(2, 44, 34, 0.9)",
          backdropFilter: "blur(6px)",
          borderBottom: "2px solid #10b981",
          color: "#a7f3d0",
          fontFamily: "'VT323', monospace",
          fontSize: "20px",
          position: "absolute",
          top: 0,
          left: 0,
          right: 0,
          zIndex: 10,
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "8px",
        }}
      >
        <span>🕸️ Graphify Clinical Knowledge Web</span>
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "12px",
            fontSize: "16px",
          }}
        >
          <span style={{ color: "#38bdf8" }}>● Session</span>
          <span style={{ color: "#34d399" }}>● Substance</span>
          <span style={{ color: "#fbbf24" }}>● Compound / Effect</span>
          <button
            type="button"
            onClick={handleResetView}
            style={{
              backgroundColor: "#065f46",
              color: "#ecfdf5",
              border: "1px solid #34d399",
              borderRadius: "6px",
              padding: "2px 10px",
              cursor: "pointer",
              fontFamily: "'VT323', monospace",
              fontSize: "16px",
            }}
          >
            🎯 Fit View
          </button>
        </div>
      </div>

      {/* Subtle Hint Pill when nothing is hovered */}
      {!activeNode && (
        <div
          style={{
            position: "absolute",
            bottom: "12px",
            right: "14px",
            zIndex: 10,
            backgroundColor: "rgba(15, 23, 42, 0.78)",
            border: "1px solid rgba(52, 211, 153, 0.35)",
            borderRadius: "999px",
            padding: "4px 12px",
            color: "#94a3b8",
            fontSize: "12px",
            fontFamily: "system-ui, sans-serif",
            pointerEvents: "none",
          }}
        >
          Hover or tap a node to inspect clinical links
        </div>
      )}

      {/* Floating Glassmorphic Knowledge Card */}
      {activeNode && (
        <div
          style={{
            position: "absolute",
            bottom: "14px",
            left: "14px",
            maxWidth: "340px",
            backgroundColor: "rgba(2, 6, 23, 0.92)",
            backdropFilter: "blur(10px)",
            border: `2px solid ${activeNode.color}`,
            borderRadius: "12px",
            padding: "12px 15px",
            color: "#f8fafc",
            zIndex: 20,
            pointerEvents: "none",
            boxShadow: `0 8px 28px rgba(0,0,0,0.6), 0 0 14px ${activeNode.color}33`,
            fontFamily: "system-ui, sans-serif",
          }}
        >
          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: "8px",
              marginBottom: "6px",
            }}
          >
            <span
              style={{
                width: "10px",
                height: "10px",
                borderRadius: "50%",
                backgroundColor: activeNode.color,
                boxShadow: `0 0 8px ${activeNode.color}`,
                display: "inline-block",
              }}
            />
            <strong style={{ fontSize: "15.5px", color: activeNode.color }}>
              {activeNode.id}
            </strong>
            <span
              style={{
                fontSize: "11px",
                padding: "2px 7px",
                borderRadius: "999px",
                backgroundColor: "rgba(255,255,255,0.08)",
                color: "#cbd5e1",
              }}
            >
              {activeNode.role}
            </span>
          </div>

          {summaries[activeNode.id] ? (
            <p
              style={{
                margin: "0 0 8px 0",
                fontSize: "12.5px",
                lineHeight: 1.45,
                color: "#e2e8f0",
              }}
            >
              {summaries[activeNode.id]}
            </p>
          ) : activeNode.group === 1 ? (
            <p
              style={{
                margin: "0 0 8px 0",
                fontSize: "12px",
                color: "#94a3b8",
              }}
            >
              Click this item in the log stream above to generate its full
              clinical profile & compound links.
            </p>
          ) : null}

          {activeConnections.length > 0 && (
            <div style={{ display: "flex", flexWrap: "wrap", gap: "5px" }}>
              {activeConnections.slice(0, 6).map((rel, idx) => (
                <span
                  key={idx}
                  style={{
                    fontSize: "11px",
                    padding: "3px 8px",
                    borderRadius: "999px",
                    backgroundColor: "rgba(16, 185, 129, 0.18)",
                    border: "1px solid rgba(52, 211, 153, 0.45)",
                    color: "#a7f3d0",
                  }}
                >
                  {rel}
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      <ForceGraph2D
        graphRef={fgRef}
        width={dimensions.width}
        height={dimensions.height}
        backgroundColor="rgba(0,0,0,0)"
        graphData={graphData}
        cooldownTicks={90}
        onEngineStop={() => {
          if (fgRef.current && graphData.nodes.length > 1) {
            fgRef.current.zoomToFit(450, 80);
          }
        }}
        onNodeHover={(node) => setHoveredNode(node || null)}
        onNodeClick={handleNodeClick}
        onBackgroundClick={() => setSelectedNode(null)}
        linkColor={(link) => {
          if (!activeNode) return "rgba(148, 163, 184, 0.3)";
          const s =
            typeof link.source === "object" ? link.source.id : link.source;
          const t =
            typeof link.target === "object" ? link.target.id : link.target;
          return s === activeNode.id || t === activeNode.id
            ? "#34d399"
            : "rgba(148, 163, 184, 0.08)";
        }}
        linkWidth={(link) => {
          if (!activeNode) return 1.2;
          const s =
            typeof link.source === "object" ? link.source.id : link.source;
          const t =
            typeof link.target === "object" ? link.target.id : link.target;
          return s === activeNode.id || t === activeNode.id ? 2.6 : 0.6;
        }}
        linkDirectionalParticles={(link) => {
          if (!activeNode) return 1;
          const s =
            typeof link.source === "object" ? link.source.id : link.source;
          const t =
            typeof link.target === "object" ? link.target.id : link.target;
          return s === activeNode.id || t === activeNode.id ? 3 : 0;
        }}
        linkDirectionalParticleSpeed={0.005}
        linkDirectionalParticleWidth={2.5}
        linkDirectionalParticleColor={() => "#34d399"}
        d3VelocityDecay={0.28}
        // Only draw link labels for the active node's edges (or when zoomed way in)
        linkCanvasObjectMode={() => "after"}
        linkCanvasObject={(link, ctx, globalScale) => {
          const start = link.source;
          const end = link.target;
          if (typeof start !== "object" || typeof end !== "object") return;

          const isConnected =
            activeNode &&
            (start.id === activeNode.id || end.id === activeNode.id);
          if (!isConnected && globalScale < 2.1) return;

          const label = link.name;
          if (!label) return;

          const midX = (start.x + end.x) / 2;
          const midY = (start.y + end.y) / 2;
          const fontSize = Math.max(10 / globalScale, 3.2);

          ctx.save();
          ctx.font = `600 ${fontSize}px system-ui, sans-serif`;
          const textWidth = ctx.measureText(label).width;
          const padX = fontSize * 0.45;
          const padY = fontSize * 0.25;

          ctx.fillStyle = "rgba(2, 6, 23, 0.88)";
          ctx.beginPath();
          ctx.roundRect(
            midX - textWidth / 2 - padX,
            midY - fontSize / 2 - padY,
            textWidth + padX * 2,
            fontSize + padY * 2,
            3,
          );
          ctx.fill();

          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillStyle = "#a7f3d0";
          ctx.fillText(label, midX, midY);
          ctx.restore();
        }}
        // Glowing orb + crisp pill label below each node
        nodeCanvasObject={(node, ctx, globalScale) => {
          const isHighlighted = !activeNode || highlightNeighbors.has(node.id);
          const isPrimary = activeNode && activeNode.id === node.id;
          const radius = node.group === 0 ? 7.5 : node.group === 1 ? 6.5 : 4.8;

          ctx.save();
          ctx.globalAlpha = isHighlighted ? 1 : 0.16;

          // Outer glow halo
          ctx.beginPath();
          ctx.arc(
            node.x,
            node.y,
            radius + (isPrimary ? 2.5 : 1),
            0,
            2 * Math.PI,
            false,
          );
          ctx.fillStyle = `${node.color}33`;
          ctx.fill();

          // Core glowing orb
          ctx.beginPath();
          ctx.arc(node.x, node.y, radius, 0, 2 * Math.PI, false);
          ctx.shadowColor = node.color;
          ctx.shadowBlur = isHighlighted ? (isPrimary ? 18 : 10) : 0;
          ctx.fillStyle = node.color;
          ctx.fill();
          ctx.shadowBlur = 0;

          // Crisp pill label underneath
          const label = node.id;
          const fontSize = Math.max(11.5 / globalScale, 3.6);
          ctx.font = `600 ${fontSize}px system-ui, sans-serif`;
          const textWidth = ctx.measureText(label).width;
          const padX = fontSize * 0.5;
          const padY = fontSize * 0.25;
          const labelY = node.y + radius + fontSize * 0.75 + 2;

          ctx.fillStyle = isPrimary
            ? "rgba(6, 78, 59, 0.95)"
            : "rgba(2, 6, 23, 0.82)";
          ctx.strokeStyle = isPrimary
            ? node.color
            : "rgba(148, 163, 184, 0.25)";
          ctx.lineWidth = 0.8 / globalScale;

          ctx.beginPath();
          ctx.roundRect(
            node.x - textWidth / 2 - padX,
            labelY - fontSize / 2 - padY,
            textWidth + padX * 2,
            fontSize + padY * 2,
            4 / globalScale,
          );
          ctx.fill();
          ctx.stroke();

          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillStyle = "#f8fafc";
          ctx.fillText(label, node.x, labelY);

          node.__hitRadius = Math.max(radius + 6, textWidth / 2);
          ctx.restore();
        }}
        nodePointerAreaPaint={(node, color, ctx) => {
          ctx.fillStyle = color;
          ctx.beginPath();
          ctx.arc(node.x, node.y, 12, 0, 2 * Math.PI, false);
          ctx.fill();
        }}
      />
    </div>
  );
}
