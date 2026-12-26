# Engineering Onboarding

## Local setup
Clone the monorepo and run the setup script, which installs Python 3.12, Node 20, and Docker. Copy the example environment file to .env and fill in the database URL. Start the stack with docker compose up, then open localhost port 8000 to verify the API is healthy.

## Code review
Every pull request needs one approving review before merging. Keep pull requests under 400 changed lines where possible. The CI pipeline runs linting, unit tests, and a type check on every push, and a red pipeline blocks merging.

## Deployments
Production deploys happen automatically when code merges to the main branch. Deploys use a rolling strategy, and the previous version stays available for instant rollback. Never deploy manually on a Friday afternoon unless it is an incident fix.

## Incident response
If production is down, page the on-call engineer through the incident channel. The on-call engineer acknowledges within 15 minutes. After every incident, the team writes a blameless postmortem within three working days.
