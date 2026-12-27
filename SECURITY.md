# Security policy

Report a vulnerability privately through GitHub: open the repository's **Security** tab and
choose **Report a vulnerability**. Do not open a public issue for a security problem.

ProvGauge reads local files, writes reports to the output folder, and sends case data to
the model providers named in the run's configuration. Relevant reports include a way to make
ProvGauge send data to an endpoint the user did not configure, read or write files outside
the paths given on the command line, or expose an API key in a report, log, or checkpoint.

Supported versions: the latest release on the `main` branch.
