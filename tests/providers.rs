//! The plugin as an editor links it: its providers reach the chat's list.

use ai_plugin as _;

#[test]
fn every_provider_is_offered_once() {
    let ids: Vec<&str> = agent_chat_core::provider_crates()
        .iter()
        .flat_map(|provider| provider.entries())
        .map(|entry| entry.id)
        .collect();
    assert!(ids.len() >= 9, "{ids:?}");
    let mut unique = ids.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), ids.len(), "{ids:?}");
}
