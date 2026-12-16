<!-- coderabbit-ai-generated:v1 -->

<!-- actionable-findings-layout:v1 -->

## Review comments

#### Architecture Findings

<dl><dd>

<details>
<summary>&nbsp;&nbsp;<sub><picture><source media="(prefers-color-scheme: dark)" srcset="https://storage.googleapis.com/coderabbit_public_assets/review-finding-badges-v1/compact-v1/minor-dark.svg" /><source media="(prefers-color-scheme: light)" srcset="https://storage.googleapis.com/coderabbit_public_assets/review-finding-badges-v1/compact-v1/minor.svg" /><img width="37" height="16" alt="Minor" src="https://storage.googleapis.com/coderabbit_public_assets/review-finding-badges-v1/compact-v1/minor.svg" /></picture></sub> · 2</summary>

<dl><dd>

<sub><picture><source media="(prefers-color-scheme: dark)" srcset="https://storage.googleapis.com/coderabbit_public_assets/review-finding-badges-v1/compact-v1/minor-dark.svg" /><source media="(prefers-color-scheme: light)" srcset="https://storage.googleapis.com/coderabbit_public_assets/review-finding-badges-v1/compact-v1/minor.svg" /><img width="37" height="16" alt="Minor" src="https://storage.googleapis.com/coderabbit_public_assets/review-finding-badges-v1/compact-v1/minor.svg" /></picture></sub> · Oversight now makes fleet observation and dashboard shutdown wait for each…

<dl><dd>

<!-- actionable-architecture-row:start -->

<!-- severity:minor -->

<div>Oversight now makes fleet observation and dashboard shutdown wait for each project&apos;s SQLite open or close to settle. If one registered project&apos;s operation is still stalled when cancellation arrives, the base could unwind the collector while its worker remained active; the new code deliberately keeps the collector waiting, even after repeated cancellation. The fleet join cannot publish the snapshot or pass it to analysis during that wait, a queued Run Now cycle cannot acquire the cycle lock, and shutdown joins the affected cycle before stopping later services. When the database operation settles, timeout or cancellation handling can resume. Observation no longer enforces its documented hard outer collection timeout for this path; the SQLite busy timeout does not bound the entire open and close lifecycle.</div>

<!-- actionable-architecture-row:end -->

</dd></dl>

<sub><picture><source media="(prefers-color-scheme: dark)" srcset="https://storage.googleapis.com/coderabbit_public_assets/review-finding-badges-v1/compact-v1/minor-dark.svg" /><source media="(prefers-color-scheme: light)" srcset="https://storage.googleapis.com/coderabbit_public_assets/review-finding-badges-v1/compact-v1/minor.svg" /><img width="37" height="16" alt="Minor" src="https://storage.googleapis.com/coderabbit_public_assets/review-finding-badges-v1/compact-v1/minor.svg" /></picture></sub> · The new pytest push guard decides whether a push is local before Git runs,…

<dl><dd>

<!-- actionable-architecture-row:start -->

<!-- severity:minor -->

<div>The new pytest push guard decides whether a push is local before Git runs, but its decision can refer to a different repository from the one Git uses. For a shell-wrapped push that changes directory, the lookup uses the wrapper&apos;s starting directory, not the later shell directory. An unresolved remote is refused, but a valid local remote in the starting repository can make the guard allow a same-named remote that Git resolves off-machine in the destination repository. The base had no remote-push check; the PR adds a documented isolation guarantee that this supported shell path does not enforce. A live write would still require a reachable remote and credentials with push access.</div>

<!-- actionable-architecture-row:end -->

</dd></dl>

</dd></dl>

</details>

<details>
<summary>&nbsp;&nbsp;<sub><picture><source media="(prefers-color-scheme: dark)" srcset="https://storage.googleapis.com/coderabbit_public_assets/review-finding-badges-v1/compact-v1/trivial-dark.svg" /><source media="(prefers-color-scheme: light)" srcset="https://storage.googleapis.com/coderabbit_public_assets/review-finding-badges-v1/compact-v1/trivial.svg" /><img width="38" height="16" alt="Trivial" src="https://storage.googleapis.com/coderabbit_public_assets/review-finding-badges-v1/compact-v1/trivial.svg" /></picture></sub> · The new pytest refusal path sends resolved remote URLs to test failure…</summary>

<dl><dd>

<!-- actionable-architecture-row:start -->

<!-- severity:trivial -->

<div>The new pytest refusal path sends resolved remote URLs to test failure output. If an unmarked test attempts a push to a remote with a credential embedded in its URL, the guard blocks the push but records the unredacted destination in both the exception and the refusal list. Catching the exception does not prevent teardown from printing the recorded URL. The base did not have this refusal-to-output path. Exposure is to readers of the resulting test output; no current credential-bearing remote or disclosure was established.</div>

<!-- actionable-architecture-row:end -->

</dd></dl>

</details>

</dd></dl>

#### Inline Comments

<dl><dd>

<details>
<summary>&nbsp;&nbsp;<sub><picture><source media="(prefers-color-scheme: dark)" srcset="https://storage.googleapis.com/coderabbit_public_assets/review-finding-badges-v1/compact-v1/minor-dark.svg" /><source media="(prefers-color-scheme: light)" srcset="https://storage.googleapis.com/coderabbit_public_assets/review-finding-badges-v1/compact-v1/minor.svg" /><img width="37" height="16" alt="Minor" src="https://storage.googleapis.com/coderabbit_public_assets/review-finding-badges-v1/compact-v1/minor.svg" /></picture></sub> · 8</summary>

<dl><dd>

<ol>
<li><a href="https://app.coderabbit.ai/change-stack/xsovad06/sova/pull/1705/commits/99890ac51dd44907209ed6a7d24808387f9f2905/runs/a37b690b-62be-44c9-9214-9faadd9d55e9/files?cs_source=review_comment&amp;file=tests%2Fconftest.py#finding-0467a10b5dce05c577dd0978">Apply Git URL rewriting before accepting a local path.</a><!-- actionable-inline:d3c839a27fbcdd8cc44834ded407c11e2c00738ad0be0e206d9cce2d71e58862 --></li>
<li><a href="https://app.coderabbit.ai/change-stack/xsovad06/sova/pull/1705/commits/99890ac51dd44907209ed6a7d24808387f9f2905/runs/a37b690b-62be-44c9-9214-9faadd9d55e9/files?cs_source=review_comment&amp;file=tests%2Fconftest.py#finding-eb3f3db5c54402f9f99adf86">Resolve agent commands with their effective PATH.</a><!-- actionable-inline:10b14bd15b6b381dab6a1a603e225feeb47dffd744251efd0ac2c3f0423a65d7 --></li>
</ol>

</dd></dl>

</details>

</dd></dl>

---

<!-- autofix_checkbox_start -->
- [ ] <!-- {"checkboxId":"4b0d0e0a-96d7-4f10-b296-3a18ea78f0b9"} --> Ask CodeRabbit to fix comments on this review
<!-- autofix_checkbox_end -->


<details>
<summary>Prompt to fix all issues</summary>

Verify each finding against the current code and only fix it if needed.

<!-- actionable-architecture-row:start -->

<!-- severity:trivial -->

<div>The new pytest refusal path sends resolved remote URLs to test failure output. If an unmarked test attempts a push to a remote with a credential embedded in its URL, the guard blocks the push but records the unredacted destination in both the exception and the refusal list. Catching the exception does not prevent teardown from printing the recorded URL. The base did not have this refusal-to-output path. Exposure is to readers of the resulting test output; no current credential-bearing remote or disclosure was established.</div>

<!-- actionable-architecture-row:end -->

</details>

<!-- This is an auto-generated comment by CodeRabbit for review status -->

<!-- coderabbit-review-publication v1 publication=56e8caf7-e16d-479a-b44c-f0d1a7fd7c7a attempt=a430768b-4728-409b-bc9a-746682a75c4a batch=1/1 -->
