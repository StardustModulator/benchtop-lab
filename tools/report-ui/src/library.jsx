// SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
// SPDX-License-Identifier: Apache-2.0
//
// The OpenUI component library of the report card's "Next experiment" section. The program it renders comes from
// benchtop_grade.report._retry.retry_program, which passes arguments in the prop order below. The components
// show numbers the grader measured; they never compute a score.
import { createLibrary, defineComponent, useTriggerAction } from "@openuidev/react-lang";
import { useId, useState } from "react";
import { z } from "zod/v4";

// Text with Markdown code spans, as everywhere in the report.
function Spans({ text }) {
  return text.split(/`([^`]+)`/).map((part, i) => (i % 2 ? <code key={i}>{part}</code> : part));
}

const Blocker = defineComponent({
  name: "Blocker",
  description: "An unmet criterion of the next grade level, its measured value and what closes the gap",
  props: z.object({ requirement: z.string(), measured: z.string(), step: z.string() }),
  component: ({ props }) => (
    <li>
      <span className="blocker-name"><Spans text={props.requirement} /></span>
      <span className="detail">Measured: <Spans text={props.measured} /></span>
      <span><Spans text={props.step} /></span>
    </li>
  ),
});

const Experiment = defineComponent({
  name: "Experiment",
  description: "One change to test, chosen from a measured failure category",
  props: z.object({
    id: z.string(),
    title: z.string(),
    count: z.number(),
    failures: z.number(),
    evidence: z.string(),
    payoff: z.string(),
    change: z.string(),
    baseline: z.string(),
    seeds: z.string(),
    docs: z.string(),
  }),
  component: ({ props }) => (
    <div className="experiment">
      <h4>{props.title}</h4>
      <p><Spans text={props.evidence} />{props.payoff && ` ${props.payoff}`}</p>
      <dl className="spec">
        <div><dt>Change</dt><dd><Spans text={props.change} /></dd></div>
        <div><dt>Compare with</dt><dd>{props.baseline}</dd></div>
        <div><dt>Watch first</dt><dd>{props.seeds}</dd></div>
        {props.docs && <div><dt>Docs page</dt><dd>{props.docs}</dd></div>}
      </dl>
    </div>
  ),
});

// The plan as Markdown, for a lab notebook or reflections.md.
export function planText(level, experiment, prediction, command) {
  return [
    `# Next experiment: towards ${level}`,
    "",
    `- Failure: ${experiment.title}. ${experiment.evidence}`,
    ...(experiment.payoff ? [`- Ceiling: ${experiment.payoff}`] : []),
    `- Change: ${experiment.change}`,
    `- Prediction: ${prediction.trim() || "(not written)"}`,
    `- Compare with: ${experiment.baseline}`,
    `- Watch first: ${experiment.seeds}`,
    "",
    "```bash",
    command,
    "```",
    "",
  ].join("\n");
}

function Plan({ props, renderNode }) {
  const trigger = useTriggerAction();
  const name = useId();
  const [picked, setPicked] = useState(0);
  const [prediction, setPrediction] = useState("");
  const chosen = props.experiments[picked];
  const copy = (label, text) => trigger(label, undefined, { type: "copy_text", params: { label, text } });
  return (
    <>
      <h3>Still needed for {props.level}</h3>
      <ul className="blockers">{renderNode(props.blockers)}</ul>
      {chosen && (
        <>
          <h3>One change to test</h3>
          <fieldset className="choices">
            <legend>Which failure will you work on?</legend>
            <div className="options">
              {props.experiments.map((experiment, i) => (
                <label className="choice" key={experiment.props.id}>
                  <input type="radio" name={name} checked={i === picked} onChange={() => setPicked(i)} />
                  <span>
                    {experiment.props.title}
                    <span className="detail">{experiment.props.count} of {experiment.props.failures} failures</span>
                  </span>
                </label>
              ))}
            </div>
          </fieldset>
          {renderNode(chosen)}
          <label className="prediction">
            Your prediction, before you run it
            <textarea
              value={prediction}
              onChange={(event) => setPrediction(event.target.value)}
              aria-describedby={`${name}-kept`}
            />
          </label>
          <p className="detail" id={`${name}-kept`}>Kept only on this page until you copy the plan.</p>
          <p className="prose">{props.note}</p>
        </>
      )}
      <h3>Grade the next attempt</h3>
      <pre tabIndex={0}><code>{props.command}</code></pre>
      <div className="retry-actions">
        {chosen && (
          <button
            type="button"
            className="primary"
            onClick={() => copy("Plan", planText(props.level, chosen.props, prediction, props.command))}
          >
            Copy plan
          </button>
        )}
        <button type="button" onClick={() => copy("Command", props.command)}>Copy command</button>
      </div>
    </>
  );
}

const RetryPlan = defineComponent({
  name: "RetryPlan",
  description: "From a grade to the next attempt: what blocks the next level and one change to test",
  props: z.object({
    level: z.string(),
    blockers: z.array(Blocker.ref),
    experiments: z.array(Experiment.ref),
    command: z.string(),
    note: z.string(),
  }),
  component: Plan,
});

export const library = createLibrary({ root: "RetryPlan", components: [RetryPlan, Blocker, Experiment] });
