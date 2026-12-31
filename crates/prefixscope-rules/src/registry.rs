use prefixscope_core::RuleFinding;

use crate::{
    CacheRule, Ps001VolatileTimestamp, Ps002ToolOrder, Ps003MidSessionToolShift,
    Ps004DynamicPrepend, Ps005HistoryMutation, Ps006TtlExpiry, Ps007BreakpointMisaligned,
    Ps008DestructiveCompaction, Ps009ToolDescriptionDrift, Ps010MissingCacheControl,
    Ps011ModelSwitch, Ps012UnsortedListInSystem, Ps013VolatileCacheKey, TurnDiffContext,
};

/// Registry that executes all configured `CacheRule`s (`PS001`..`PS008`) on a turn diff context.
pub struct RuleRegistry {
    rules: Vec<Box<dyn CacheRule>>,
}

impl Default for RuleRegistry {
    fn default() -> Self {
        Self::default_registry()
    }
}

impl RuleRegistry {
    /// Creates an empty rule registry.
    #[must_use]
    pub fn empty() -> Self {
        Self { rules: Vec::new() }
    }

    /// Creates the built-in registry containing all 13 rules (`PS001`..`PS013`).
    #[must_use]
    pub fn default_registry() -> Self {
        let mut reg = Self::empty();
        reg.register(Box::new(Ps001VolatileTimestamp));
        reg.register(Box::new(Ps002ToolOrder));
        reg.register(Box::new(Ps003MidSessionToolShift));
        reg.register(Box::new(Ps004DynamicPrepend));
        reg.register(Box::new(Ps005HistoryMutation));
        reg.register(Box::new(Ps006TtlExpiry));
        reg.register(Box::new(Ps007BreakpointMisaligned));
        reg.register(Box::new(Ps008DestructiveCompaction));
        reg.register(Box::new(Ps009ToolDescriptionDrift));
        reg.register(Box::new(Ps010MissingCacheControl));
        reg.register(Box::new(Ps011ModelSwitch));
        reg.register(Box::new(Ps012UnsortedListInSystem));
        reg.register(Box::new(Ps013VolatileCacheKey));
        reg
    }

    /// Appends a rule implementation to the registry.
    pub fn register(&mut self, rule: Box<dyn CacheRule>) {
        self.rules.push(rule);
    }

    /// Evaluates all registered rules against `ctx` and collects emitted findings.
    #[must_use]
    pub fn evaluate(&self, ctx: &TurnDiffContext<'_>) -> Vec<RuleFinding> {
        self.rules
            .iter()
            .filter_map(|rule| rule.check(ctx))
            .collect()
    }

    /// Lists all registered rule codes in evaluation order.
    #[must_use]
    pub fn codes(&self) -> Vec<&'static str> {
        self.rules.iter().map(|r| r.code()).collect()
    }
}
