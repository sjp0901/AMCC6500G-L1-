# Vibe Coding Log

## Tool Selected: Claude Code

I chose Claude Code as my AI coding assistant for this assignment. As a command-line integrated tool, Claude Code operates directly within the terminal environment, making it well-suited for tasks that involve environment setup, file generation, and code execution in a single workflow without switching between tools.

## Prompting Strategy

Rather than providing a detailed technical specification upfront, I adopted a conversational prompting strategy. I first described the assignment objective broadly, then asked Claude to analyze the three project options and recommend the easiest one to complete. This allowed me to make an informed decision before committing to an implementation path. Once I selected the Mini Vision Transformer, I delegated the full implementation to Claude, including environment detection, dependency installation, code generation, and execution verification.

For the code itself, I did not write any prompts describing specific architecture details. I simply confirmed the project choice and let Claude determine the appropriate structure, including PatchEmbedding, TransformerEncoderBlock, and the classification head. When I requested richer demo output, I described the goal in plain language rather than specifying which functions to add.

## What Worked Well

The end-to-end workflow was smooth. Claude correctly identified that PyTorch was not installed in the active environment, selected the right pip binary, installed the CPU-only build, generated the full ViT implementation, and ran it successfully. The model architecture matched the standard ViT-Base/16 specification (86.5M parameters) without any manual correction. GitHub upload via the gh CLI was also handled entirely by Claude after I authenticated.

## What Did Not Work

The main friction point was the PyTorch installation step. Because the conda base environment did not have torch pre-installed, the installation took several minutes due to the 190MB package size over WSL. There were also two rounds of tool permission prompts during environment detection that required manual confirmation before proceeding.

## Iterations and First-Run Success

The total number of prompt rounds was approximately 10, most of which were clarification and decision steps rather than debugging. The generated code ran successfully on the first attempt with no errors. No manual code edits were made at any point. The only failure encountered was a cosmetic warning from Windows CMD about UNC paths, which did not affect execution.
