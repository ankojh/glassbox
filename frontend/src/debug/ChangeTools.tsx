import { TextControlPanel } from "./TextControlPanel";
import { EmbeddingWorkbench } from "../embed/EmbeddingWorkbench";
import { NormWorkbench } from "../norm/NormWorkbench";
import { QkvWorkbench } from "../qkv/QkvWorkbench";
import { PositionWorkbench } from "../position/PositionWorkbench";
import { ScoresWorkbench } from "../scores/ScoresWorkbench";
import { MixWorkbench } from "../mix/MixWorkbench";
import { MlpWorkbench } from "../mlp/MlpWorkbench";
import { ReadoutWorkbench } from "../readout/ReadoutWorkbench";
import { SamplingWorkbench } from "../sampling/SamplingWorkbench";
import { CacheWorkbench } from "../cache/CacheWorkbench";
import { WeightsWorkbench } from "../weights/WeightsWorkbench";
import { SurgeryWorkbench } from "../surgery/SurgeryWorkbench";
import { Fold } from "../shell/Page";

/** Each reads the paused run when it is opened, so they stay closed until one is needed. */
export const CHANGE_TOOLS = (
  <div className="page-folds">
    <Fold title="The text and how it is cut"><TextControlPanel /></Fold>
    <Fold title="The list of numbers of each token" hint="embeddings"><EmbeddingWorkbench mode="control" compact /></Fold>
    <Fold title="Keeping the numbers in range" hint="norms"><NormWorkbench mode="control" compact /></Fold>
    <Fold title="Questions, labels and values" hint="query, key and value"><QkvWorkbench mode="control" compact /></Fold>
    <Fold title="Where each token stands" hint="positions, RoPE"><PositionWorkbench mode="control" compact /></Fold>
    <Fold title="Who looks at whom" hint="attention scores, masks and softmax"><ScoresWorkbench mode="control" compact /></Fold>
    <Fold title="What attention brings back" hint="value mix"><MixWorkbench mode="control" compact /></Fold>
    <Fold title="The small network in each layer" hint="MLP"><MlpWorkbench mode="control" compact /></Fold>
    <Fold title="From the last layer to the chances" hint="readout"><ReadoutWorkbench mode="control" compact /></Fold>
    <Fold title="How the next token is picked" hint="sampling"><SamplingWorkbench mode="control" compact /></Fold>
    <Fold title="Saved keys and values" hint="KV cache"><CacheWorkbench mode="control" compact /></Fold>
    <Fold title="The learned numbers" hint="weights"><WeightsWorkbench mode="control" compact /></Fold>
    <Fold title="Switches and the order of the layers" hint="surgery"><SurgeryWorkbench mode="control" compact /></Fold>
  </div>
);
