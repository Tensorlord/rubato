import 'package:flutter/widgets.dart';

/// Disposes [disposers] when the pumped tree unmounts.
///
/// Why this exists: flutter_test verifies the "no pending timers"
/// invariant inside `_runTestBody` (binding.dart) — BEFORE any
/// `tester.addTearDown` callback registered outside the tree runs. A
/// ChangeNotifier controller that owns a periodic timer (e.g.
/// AuthController's refresh timer) therefore has to be disposed from
/// INSIDE the widget tree, exactly like production does (RubatoApp
/// disposes its held controllers in State.dispose). Bare-screen harnesses
/// that pump a screen under hand-built providers must use this host or the
/// invariant fires even though a tearDown eventually calls dispose.
class DisposeOnUnmount extends StatefulWidget {
  const DisposeOnUnmount({
    super.key,
    required this.disposers,
    required this.child,
  });

  final List<VoidCallback> disposers;
  final Widget child;

  @override
  State<DisposeOnUnmount> createState() => _DisposeOnUnmountState();
}

class _DisposeOnUnmountState extends State<DisposeOnUnmount> {
  @override
  void dispose() {
    for (final VoidCallback disposer in widget.disposers) {
      disposer();
    }
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => widget.child;
}
