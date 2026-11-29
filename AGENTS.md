# Agents

Read these before changing the package:

- [DEVELOPMENT.md](DEVELOPMENT.md): build, layout, and the rules a change must keep
- [TESTING.md](TESTING.md): unit, conformance and live tests
- [README.md](README.md): what the package does, and links to the user docs in `docs/`

Test with `hatch test` (or `python -m pytest -n auto` from a virtualenv), format and lint with
`hatch fmt`, and type check with `hatch run typing`. Don't run `tests_integ/` unless asked: it
creates experiments and costs evaluator calls.
