// Moves user-story issues between Todo / In progress / In review / Done.
// Called from .github/workflows/story-status.yml through actions/github-script.

const STATUS_LABELS = {
  'Todo': 'status: todo',
  'In progress': 'status: in progress',
  'In review': 'status: in review',
  'Done': null, // a closed issue needs no label
};
const ALL_STATUS_LABELS = Object.values(STATUS_LABELS).filter(Boolean);
const LINK_RE = /\b(close[sd]?|fix(?:e[sd])?|resolve[sd]?|refs?)\s+#(\d+)/gi;

// Issue numbers the PR body links to; closingOnly keeps Closes/Fixes/Resolves and drops Refs.
function linkedIssues(body, closingOnly = false) {
  const numbers = new Set();
  for (const match of (body || '').matchAll(LINK_RE)) {
    if (closingOnly && /^refs?$/i.test(match[1])) continue;
    numbers.add(Number(match[2]));
  }
  return [...numbers];
}

function targets(context) {
  const { eventName, payload } = context;

  if (eventName === 'issues') {
    const issue = payload.issue;
    switch (payload.action) {
      case 'opened':
      case 'reopened':
        return [[issue.number, issue.assignees.length ? 'In progress' : 'Todo']];
      case 'assigned':
        return [[issue.number, 'In progress']];
      case 'unassigned':
        return issue.assignees.length ? [] : [[issue.number, 'Todo']];
      case 'closed':
        return [[issue.number, 'Done']];
    }
    return [];
  }

  if (eventName === 'pull_request') {
    const pr = payload.pull_request;
    if (payload.action === 'closed') {
      // A merged Closes/Fixes PR finishes its story; a merged Refs PR was partial work,
      // so that story goes back to In progress.
      const closing = new Set(pr.merged ? linkedIssues(pr.body, true) : []);
      return linkedIssues(pr.body).map((n) => [n, closing.has(n) ? 'Done' : 'In progress']);
    }
    const status = pr.draft ? 'In progress' : 'In review';
    return linkedIssues(pr.body).map((n) => [n, status]);
  }
  return [];
}

async function setLabel(github, repo, number, status, core) {
  const { data: issue } = await github.rest.issues.get({ ...repo, issue_number: number });
  if (issue.pull_request) return false; // "#N" pointed at a PR, not a story
  if (issue.state === 'closed' && status !== 'Done') {
    core.info(`#${number} is closed; leaving it as Done`);
    return false;
  }
  const current = issue.labels.map((l) => (typeof l === 'string' ? l : l.name));
  for (const name of current.filter((l) => ALL_STATUS_LABELS.includes(l) && l !== STATUS_LABELS[status])) {
    try {
      await github.rest.issues.removeLabel({ ...repo, issue_number: number, name });
    } catch (err) {
      // Another run on the same issue (for example the PR merge and the issue closing) got there first.
      if (err.status !== 404) throw err;
      core.info(`#${number} no longer has "${name}"`);
    }
  }
  const wanted = STATUS_LABELS[status];
  if (wanted && !current.includes(wanted)) {
    await github.rest.issues.addLabels({ ...repo, issue_number: number, labels: [wanted] });
  }
  return true;
}

async function setProjectStatus(github, repo, number, status, projectNumber, core) {
  const { repository } = await github.graphql(
    `query($owner: String!, $name: String!, $number: Int!) {
      repository(owner: $owner, name: $name) {
        issue(number: $number) {
          projectItems(first: 20) { nodes { id project { id number } } }
        }
      }
    }`,
    { owner: repo.owner, name: repo.repo, number },
  );
  const item = repository.issue.projectItems.nodes.find((n) => n.project.number === projectNumber);
  if (!item) {
    core.info(`#${number} is not on project ${projectNumber}`);
    return;
  }
  const { node } = await github.graphql(
    `query($id: ID!) {
      node(id: $id) {
        ... on ProjectV2 {
          field(name: "Status") { ... on ProjectV2SingleSelectField { id options { id name } } }
        }
      }
    }`,
    { id: item.project.id },
  );
  const field = node.field;
  const option = field && field.options.find((o) => o.name.toLowerCase() === status.toLowerCase());
  if (!option) {
    core.warning(`Project has no Status option named "${status}"; add it on the board.`);
    return;
  }
  await github.graphql(
    `mutation($project: ID!, $item: ID!, $field: ID!, $option: String!) {
      updateProjectV2ItemFieldValue(input: {
        projectId: $project, itemId: $item, fieldId: $field,
        value: { singleSelectOptionId: $option }
      }) { projectV2Item { id } }
    }`,
    { project: item.project.id, item: item.id, field: field.id, option: option.id },
  );
}

module.exports = async ({ github, context, core }) => {
  const repo = context.repo;
  const projectNumber = Number(process.env.PROJECT_NUMBER || 0);
  const canUpdateProject = process.env.HAS_PROJECT_TOKEN === 'true' && projectNumber > 0;

  for (const [number, status] of targets(context)) {
    core.info(`#${number} -> ${status}`);
    const changed = await setLabel(github, repo, number, status, core);
    if (changed && canUpdateProject) {
      try {
        await setProjectStatus(github, repo, number, status, projectNumber, core);
      } catch (err) {
        core.warning(`Could not move #${number} on the project board: ${err.message}`);
      }
    }
  }
};

module.exports.linkedIssues = linkedIssues;
module.exports.targets = targets;
module.exports.setLabel = setLabel;
