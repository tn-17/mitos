//! Stage a complete editor configuration without changing process paths or the live editor.
use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::{anyhow, ensure, Context, Result};
use loader::{config::ConfigSources, snippets, syntax};
use workspace::{
    trust::{entry_path, TrustQuery, TrustStatus},
    ResolvedWorkspace, WorkspaceTrust,
};

use crate::config::{Config, ConfigRaw};

pub struct Profile {
    pub config: Config,
    pub root: PathBuf,
    pub languages: language::syntax::Loader,
    pub themes: Arc<theme::Loader>,
    pub theme: theme::Theme,
    pub snippets: snippets::Resources,
    pub trust: WorkspaceTrust,
    pub status: TrustStatus,
    pub prompt: bool,
    pub paths: Vec<PathBuf>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scope {
    Workspace,
    User,
    Bundled,
}

impl Profile {
    /// Read the user's configuration and only the project layers authorized for this root.
    /// The optional final keymap is TOML provided by the host, not a settings layer.
    pub fn load(
        root: &Path,
        config_file: Option<&Path>,
        lsp: bool,
        light: bool,
        keymap: Option<&str>,
    ) -> Result<Self> {
        Self::read(root, config_file, lsp, light, keymap, Scope::Workspace)
    }

    /// Keep user settings when project settings cannot be installed. Do not
    /// follow a stored grant even for lazily loaded resources such as snippets.
    pub fn load_user(
        root: &Path,
        config_file: Option<&Path>,
        lsp: bool,
        light: bool,
        keymap: Option<&str>,
    ) -> Result<Self> {
        Self::read(root, config_file, lsp, light, keymap, Scope::User)
    }

    /// Last-resort recovery independent of all external configuration and runtime assets.
    pub fn restricted(root: &Path, lsp: bool, light: bool) -> Result<Self> {
        Self::read(root, None, lsp, light, None, Scope::Bundled)
    }

    fn read(
        root: &Path,
        config_file: Option<&Path>,
        lsp: bool,
        light: bool,
        keymap: Option<&str>,
        scope: Scope,
    ) -> Result<Self> {
        let user_path = match config_file {
            Some(path) => std::path::absolute(path)?,
            None => loader::config_dir().join("config.toml"),
        };
        let user = if scope == Scope::Bundled {
            ConfigRaw::default()
        } else {
            read_layer(&user_path)?
        };
        let policy = user
            .trust_policy()
            .map_err(|e| anyhow!("{}: {e}", user_path.display()))?;
        let store = loader::workspace_trust_dir();
        let trust = match scope {
            Scope::Workspace => {
                WorkspaceTrust::embedded(root, store.clone(), (&policy).into(), lsp)?
            }
            Scope::User | Scope::Bundled => {
                WorkspaceTrust::embedded_restricted(root, store.clone(), lsp)?
            }
        };
        let root = trust
            .language_session_root()
            .expect("embedded workspace")
            .to_owned();
        let status = match trust.status(&root) {
            status @ (TrustStatus::Stale | TrustStatus::Excluded) => status,
            _ => trust.query(&root, TrustQuery::LocalConfig),
        };
        let sources = ConfigSources::new(&ResolvedWorkspace::at_root(&root), &trust);
        let local = match sources.local_file("config.toml") {
            Some(path) => read_layer(&path)?,
            None => ConfigRaw::default(),
        };
        let mut config = Config::host_config(user, local, keymap)
            .map_err(|e| anyhow!("Failed to load Mitos settings: {e}"))?;
        config.terminal.true_color = true;
        if !status.is_trusted() {
            config.editor.format.on_save = false;
            config.editor.files.auto_save = Default::default();
            config.editor.files.persistent_undo = false;
            config.editor.files.editor_config = false;
        }
        config.editor.lsp.enable &= trust.query(&root, TrustQuery::Lsp).is_trusted();

        let mut snippets = snippets::Resources::default();
        let mut paths = vec![
            user_path,
            loader::lang_config_file(),
            snippets.user_file.clone(),
            snippets::directory(&snippets.user_file),
            root.join(".mitos"),
            entry_path(&store, &root),
        ];
        if config.editor.files.editor_config {
            let path = root.join(".editorconfig");
            if path.symlink_metadata().is_ok_and(|m| m.is_file())
                || path.try_exists().is_ok_and(|exists| !exists)
            {
                paths.push(path);
            }
        }
        let mut theme_dirs = vec![loader::config_dir()];
        theme_dirs.extend_from_slice(loader::runtime_dirs());
        paths.extend(theme_dirs.iter().map(|dir| dir.join("themes")));
        let languages = if scope == Scope::Bundled {
            // No delayed disk lookups in the fallback, even after opening a new file.
            config.editor.restore_session = Some(false);
            config.editor.files.recover_unsaved = Some(false);
            snippets.user_file.clear();
            theme_dirs.clear();
            language::loader::default_lang_loader(syntax::Resources::new(Vec::new()))
        } else {
            language::loader::user_lang_loader(&sources, syntax::Resources::default())?
        };
        let themes = Arc::new(theme::Loader::new(loader::theme::Resources::new(
            theme_dirs,
        )));
        let theme = select_theme(&themes, config.theme.as_ref(), light)?;
        Ok(Self {
            config,
            root,
            languages,
            themes,
            theme,
            snippets,
            trust,
            status,
            prompt: policy.prompt,
            paths,
        })
    }
}

fn read_layer(path: &Path) -> Result<ConfigRaw> {
    match fs::read_to_string(path) {
        Ok(source) => {
            ConfigRaw::host_layer(&source).map_err(|e| anyhow!("{}: {e}", path.display()))
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(ConfigRaw::default()),
        Err(e) => Err(e).with_context(|| format!("Failed to read {}", path.display())),
    }
}

fn select_theme(
    loader: &theme::Loader,
    config: Option<&theme::Config>,
    light: bool,
) -> Result<theme::Theme> {
    let Some(config) = config else {
        return Ok(loader.default_theme());
    };
    let mode = if light {
        theme::Mode::Light
    } else {
        theme::Mode::Dark
    };
    let name = config.choose(Some(mode));
    let theme = loader
        .load(name)
        .with_context(|| format!("Failed to load theme `{name}`"))?;
    ensure!(
        theme.find_highlight_exact("ui.selection").is_some(),
        "Invalid theme `{name}`: `ui.selection` required"
    );
    Ok(theme)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_and_keymap_cannot_replace_user_trust() {
        let user = ConfigRaw::host_layer(
            r#"
            [editor.workspace-trust]
            level = "none"
            prompt = false
            [commands]
            ":personal" = ":write"
            [keys.normal]
            x = ":tern-only"
        "#,
        )
        .unwrap();
        let local = ConfigRaw::host_layer(
            r#"
            [editor.workspace-trust]
            level = "insecure"
            prompt = true
            [commands]
            ":project" = ":quit"
        "#,
        )
        .unwrap();
        let policy = user.trust_policy().unwrap();
        let overlay = r#"
            theme = "ignored"
            [editor.workspace-trust]
            prompt = true
            [commands]
            ":project" = ":write"
        "#;
        let config = Config::host_config(user, local, Some(overlay)).unwrap();
        assert_eq!(config.editor.workspace_trust, policy);
        assert!(!policy.prompt);
        assert!(config.theme.is_none());
        assert!(config.editor.commands.get("personal").is_some());
        assert_eq!(
            config.editor.commands.get("project").unwrap().commands,
            [":write"]
        );
    }

    #[test]
    fn persistence_policy_only_comes_from_the_user() {
        let project = r#"
            [editor]
            restore-session = true
            restore_session = false
            text-width = 95
            [editor.files]
            recover-unsaved = true
            recover_unsaved = false
        "#;
        let keymap = "[editor]\nrestore-session = false\nfiles.recover-unsaved = false";
        for (user, restore, recover) in [
            ("", None, None),
            (
                "[editor]\nrestore-session = false\nfiles.recover-unsaved = false",
                Some(false),
                Some(false),
            ),
            ("[editor]\nrestore-session = true", Some(true), None),
            ("[editor.files]\nrecover-unsaved = true", None, Some(true)),
        ] {
            let config = Config::host_config(
                ConfigRaw::host_layer(user).unwrap(),
                ConfigRaw::host_layer(project).unwrap(),
                Some(keymap),
            )
            .unwrap();
            assert_eq!(config.editor.restore_session, restore);
            assert_eq!(config.editor.files.recover_unsaved, recover);
            assert_eq!(config.editor.text_width, 95);
        }
    }

    #[test]
    fn project_cannot_enable_writes_or_turn_off_user_policy() {
        let layer = |source| ConfigRaw::host_layer(source).unwrap();
        let enabled = "[editor]\nauto-save = true\nauto-format = true\nfiles.persistent-undo = true\neditor-config = true";
        let disabled = enabled.replace("true", "false");
        let defaults = Config::host_config(layer(""), layer(enabled), Some(enabled)).unwrap();
        assert!(!defaults.editor.files.auto_save.focus_lost);
        assert!(!defaults.editor.format.on_save);
        assert!(!defaults.editor.files.persistent_undo);
        assert!(!defaults.editor.files.save.insert_final_newline);
        for (user, local, expected) in [
            (enabled, disabled.as_str(), true),
            (&disabled, enabled, false),
        ] {
            let config = Config::host_config(layer(user), layer(local), Some(local)).unwrap();
            assert_eq!(config.editor.files.auto_save.focus_lost, expected);
            assert_eq!(config.editor.files.persistent_undo, expected);
            assert_eq!(config.editor.files.editor_config, expected);
            assert_eq!(config.editor.format.on_save, expected);
        }
    }

    #[test]
    fn recovery_does_not_parse_project_files_or_grant_local_access() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let project = dir.path().join(".mitos");
        fs::create_dir(&project)?;
        for name in ["config.toml", "languages.toml", "snippets.toml"] {
            fs::write(project.join(name), "broken [")?;
        }
        let profile = Profile::restricted(dir.path(), true, false)?;
        assert_eq!(profile.config.editor.restore_session, Some(false));
        assert_eq!(profile.config.editor.files.recover_unsaved, Some(false));
        assert_eq!(profile.root, dir.path().canonicalize()?);
        assert!(!profile
            .trust
            .query(&profile.root, TrustQuery::LocalConfig)
            .is_trusted());
        assert!(profile.snippets.user_file.as_os_str().is_empty());
        Ok(())
    }

    #[test]
    fn selected_user_theme_must_exist_and_render() -> Result<()> {
        let dir = tempfile::tempdir()?;
        fs::create_dir(dir.path().join("themes"))?;
        fs::write(dir.path().join("themes/day.toml"), "inherits = 'default'")?;
        let loader = theme::Loader::new(loader::theme::Resources::new(vec![dir.path().to_owned()]));
        let config = theme::Config::Adaptive {
            light: "day".into(),
            dark: "night".into(),
            fallback: None,
        };
        assert_eq!(select_theme(&loader, Some(&config), true)?.name(), "day");
        assert!(select_theme(&loader, Some(&config), false).is_err());
        fs::write(dir.path().join("themes/night.toml"), "'ui.text' = 'white'")?;
        assert!(select_theme(&loader, Some(&config), false).is_err());
        Ok(())
    }
}
