import React from "react";

const NATIVE = new Set<unknown>(["input", "select", "textarea"]);
type Props = { id?: string; children?: React.ReactNode; "aria-describedby"?: string };

/**
 * Ties a caption to the control written under it. The first native control gets an id for the caption to point at, and
 * keeps its own if it has one. `hintId` names the instructions that go with it. Names the controls already have stay.
 * `controls` counts everything the caption covers, components included, so a caption over several can name the group.
 */
export function wireField(children: React.ReactNode, id: string, hintId?: string): { children: React.ReactNode; controlId?: string; controls: number } {
  let controlId: string | undefined, controls = 0;
  const each = (nodes: React.ReactNode) => (Array.isArray(nodes) ? React.Children.map(nodes, visit) : visit(nodes));
  const visit = (node: React.ReactNode): React.ReactNode => {
    if (!React.isValidElement<Props>(node)) return node;
    if (NATIVE.has(node.type)) {
      controls += 1;
      if (controlId) return node;
      controlId = node.props.id ?? id;
      const describedBy = [node.props["aria-describedby"], hintId].filter(Boolean).join(" ") || undefined;
      return React.cloneElement(node, { id: controlId, "aria-describedby": describedBy });
    }
    if (typeof node.type !== "string" && node.type !== React.Fragment) { controls += 1; return node; }
    // A control inside a label of its own is already named.
    if (node.type === "label" || node.props.children == null) return node;
    return React.cloneElement(node, undefined, each(node.props.children));
  };
  return { children: each(children), controlId, controls };
}
