// Commitlint config: enforces Conventional Commits 1.0.0 + this repository's
// scope allowlist. Reference: https://commitlint.js.org/
//
// Used by the local commit-msg hook (.githooks/commit-msg) and by
// .github/workflows/commitlint.yml, which lints PR titles and commits.
//
// The scope vocabulary is NOT written here. It lives in commit-scopes.json, the
// single machine-readable source, so that no scope name is ever spelled twice in
// two grammars. Do not add scope names to this file. The
// "Verify commitlint admits the same scope set as commit-scopes.json" step in
// commitlint.yml asks commitlint for its effective rule and fails the job unless
// it admits exactly the two tiers of commit-scopes.json.
//
// Note that `ignores` below skips whole messages before any rule runs: any
// message beginning with merge or revert plus whitespace or a colon, and any
// message carrying dependabot's sign-off anywhere in it, from any author and
// unauthenticated. For those the scope enum is never consulted at all.
//
// This is JS rather than YAML because `ignores` requires predicate functions.

const SCOPES = require("./commit-scopes.json");

module.exports = {
  extends: ["@commitlint/config-conventional"],

  ignores: [
    // Merge and revert commits are not Conventional Commits. This skips any
    // message that *starts* with either word, in any capitalisation. A message
    // that mentions either word later is linted normally.
    (message) => /^(merge|revert)[\s:]/i.test(message),
    // Dependabot's generated bodies routinely exceed body-max-line-length. This
    // is a substring match with no authentication of the author: it exempts
    // whatever carries that text, not "bot commits".
    (message) => /Signed-off-by: dependabot\[bot\]/.test(message),
  ],

  rules: {
    "type-enum": [
      2,
      "always",
      [
        "feat",
        "fix",
        "perf",
        "docs",
        "style",
        "refactor",
        "test",
        "build",
        "ci",
        "chore",
        "revert",
      ],
    ],

    "scope-enum": [2, "always", [...SCOPES.canonical, ...SCOPES.deprecated]],

    // warning only: some commits (e.g. a plain `chore:`) may omit the scope
    "scope-empty": [1, "never"],

    "header-max-length": [2, "always", 100],

    "subject-full-stop": [2, "never", "."],

    "body-leading-blank": [2, "always"],

    "footer-leading-blank": [2, "always"],

    "type-empty": [2, "never"],

    "subject-empty": [2, "never"],
  },
};
