// Checks for .github/scripts/story_status.js, run by tests/test_story_status.py with node.
const assert = require('assert');
const path = require('path');
const run = require(path.join(__dirname, '..', '..', '.github', 'scripts', 'story_status.js'));

const pr = (action, body, extra = {}) => ({
  eventName: 'pull_request',
  payload: { action, pull_request: { body, draft: false, merged: false, ...extra } },
});

// Merged: Closes -> Done, Refs -> In progress
assert.deepStrictEqual(run.targets(pr('closed', 'Closes #2\nRefs #35', { merged: true })), [
  [2, 'Done'],
  [35, 'In progress'],
]);
// Closed without merging: everything back to In progress
assert.deepStrictEqual(run.targets(pr('closed', 'Fixes #7', { merged: false })), [[7, 'In progress']]);
// Open PR: In review, draft: In progress
assert.deepStrictEqual(run.targets(pr('opened', 'Refs #35')), [[35, 'In review']]);
assert.deepStrictEqual(run.targets(pr('opened', 'Closes #2', { draft: true })), [[2, 'In progress']]);
assert.deepStrictEqual(run.linkedIssues('closes #1, Resolved #3 and refs #4', true), [1, 3]);

// A label another run already removed is not an error
(async () => {
  const calls = [];
  const github = {
    rest: {
      issues: {
        get: async () => ({ data: { state: 'closed', labels: [{ name: 'status: in review' }] } }),
        removeLabel: async () => {
          calls.push('remove');
          const err = new Error('Label does not exist');
          err.status = 404;
          throw err;
        },
        addLabels: async () => calls.push('add'),
      },
    },
  };
  const core = { info: () => {} };
  assert.strictEqual(await run.setLabel(github, {}, 2, 'Done', core), true);
  assert.deepStrictEqual(calls, ['remove']);

  // any other error still fails the run
  github.rest.issues.removeLabel = async () => {
    const err = new Error('boom');
    err.status = 500;
    throw err;
  };
  await assert.rejects(() => run.setLabel(github, {}, 2, 'Done', core), /boom/);
  console.log('story_status checks passed');
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
