//! Parse and compose user and workspace layers without filesystem effects.
use super::{keymaps::resolve_keymaps, Config, ConfigRaw, EditorSettings};
use loader::config::migration;
use std::{fmt::Display, io::Error as IOError};
use toml::de::Error as TomlError;

#[derive(Debug)]
pub enum ConfigLoadError {
    BadConfig(TomlError),
    Error(IOError),
}

impl Default for ConfigLoadError {
    fn default() -> Self {
        ConfigLoadError::Error(IOError::new(std::io::ErrorKind::NotFound, "place holder"))
    }
}

impl Display for ConfigLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConfigLoadError::BadConfig(err) => err.fmt(f),
            ConfigLoadError::Error(err) => err.fmt(f),
        }
    }
}

pub(super) fn parse_source(source: &str) -> Result<ConfigRaw, ConfigLoadError> {
    let mut value = toml::from_str(source).map_err(ConfigLoadError::BadConfig)?;
    migration::config(&mut value).map_err(ConfigLoadError::BadConfig)?;
    value.try_into().map_err(ConfigLoadError::BadConfig)
}

fn settings_from_sources(
    global_editor: Option<toml::Value>,
    global_terminal: Option<toml::Value>,
    mut local_editor: Option<toml::Value>,
    local_terminal: Option<toml::Value>,
) -> Result<EditorSettings, ConfigLoadError> {
    let table = || toml::Value::Table(Default::default());
    // Permission to keep plaintext drafts belongs to the user configuration.
    if let Some(files) = local_editor
        .as_mut()
        .and_then(|editor| editor.get_mut("files"))
        .and_then(toml::Value::as_table_mut)
    {
        files.remove("recover-unsaved");
    }
    let mut editor = migration::merge(
        global_editor.unwrap_or_else(table),
        local_editor.unwrap_or_else(table),
    );
    let terminal = migration::merge(
        global_terminal.unwrap_or_else(table),
        local_terminal.unwrap_or_else(table),
    );
    if let Some(editor) = editor.as_table_mut() {
        editor.insert("terminal".into(), terminal);
    }
    editor.try_into().map_err(ConfigLoadError::BadConfig)
}

impl ConfigRaw {
    pub(crate) fn host_layer(source: &str) -> Result<Self, ConfigLoadError> {
        parse_source(source)
    }

    /// Only the user layer can establish policy, before we open a project file.
    pub(crate) fn trust_policy(
        &self,
    ) -> Result<editor_config::WorkspaceTrustConfig, ConfigLoadError> {
        match self
            .editor
            .as_ref()
            .and_then(|editor| editor.get("workspace-trust"))
        {
            Some(policy) => policy
                .clone()
                .try_into()
                .map_err(ConfigLoadError::BadConfig),
            None => Ok(Default::default()),
        }
    }
}

impl Config {
    pub fn editor_settings(&self) -> EditorSettings {
        EditorSettings {
            editor: self.editor.clone(),
            terminal: self.terminal.clone(),
        }
    }

    /// Resolve bindings and named commands, leaving command validation to a host
    /// that may supply extra commands. Never import file or process settings.
    pub fn load_keymap(&mut self, source: &str) -> Result<(), ConfigLoadError> {
        let layer = parse_source(source)?;
        (self.keys, self.component_keys) = resolve_keymaps(layer.keys);
        self.editor.commands = layer
            .commands
            .map(|c| c.into_custom_commands())
            .unwrap_or_default();
        Ok(())
    }

    pub fn load(
        global: Result<&String, ConfigLoadError>,
        local: Result<String, ConfigLoadError>,
    ) -> Result<Config, ConfigLoadError> {
        Self::from_layers(
            global.and_then(|source| parse_source(source)),
            local.and_then(|source| parse_source(&source)),
        )
    }

    pub(super) fn from_layers(
        global: Result<ConfigRaw, ConfigLoadError>,
        local: Result<ConfigRaw, ConfigLoadError>,
    ) -> Result<Config, ConfigLoadError> {
        let (global, local) = match (global, local) {
            (Ok(global), Ok(local)) => (global, local),
            // A malformed layer wins over an unavailable layer; local errors win ties.
            (_, Err(ConfigLoadError::BadConfig(err)))
            | (Err(ConfigLoadError::BadConfig(err)), _) => {
                return Err(ConfigLoadError::BadConfig(err));
            }
            (Ok(config), Err(_)) | (Err(_), Ok(config)) => (config, ConfigRaw::default()),
            (Err(err), Err(_)) => return Err(err),
        };
        Self::compose(global, local, None)
    }

    /// Hosts validate commands after resolving their own bindings. The final
    /// layer contributes only keys and named commands, never editor settings.
    pub(crate) fn host_config(
        global: ConfigRaw,
        mut local: ConfigRaw,
        keymap: Option<&str>,
    ) -> Result<Self, ConfigLoadError> {
        if let Some(editor) = local.editor.as_mut() {
            let editor = editor.as_table_mut().ok_or_else(|| {
                ConfigLoadError::BadConfig(serde::de::Error::custom("expected table for `editor`"))
            })?;
            editor.remove("workspace-trust");
            // Host persistence is a user decision, even in trusted projects.
            editor.remove("restore-session");
            editor.remove("restore_session");
            if let Some(files) = editor.get_mut("files") {
                // A positional array could replace the entire user table.
                let files = files.as_table_mut().ok_or_else(|| {
                    ConfigLoadError::BadConfig(serde::de::Error::custom(
                        "expected table for `editor.files`",
                    ))
                })?;
                // settings_from_sources strips recover-unsaved for all frontends.
                files.remove("recover_unsaved");
                for key in [
                    "persistent-undo",
                    "persistent_undo",
                    "auto-save",
                    "auto_save",
                    "editor-config",
                    "editor_config",
                ] {
                    files.remove(key);
                }
            }
        }
        // Unlike a terminal session, a host must opt into running external
        // formatters and changing unterminated files. Migration has already
        // expanded legacy flat settings into their canonical tables.
        let on_save = global
            .editor
            .as_ref()
            .and_then(|editor| editor.get("format"))
            .and_then(|format| format.get("on-save"))
            .and_then(toml::Value::as_bool)
            .unwrap_or(false);
        let explicit_newline = [&global, &local].iter().any(|layer| {
            layer
                .editor
                .as_ref()
                .and_then(|editor| editor.get("files"))
                .and_then(|files| files.get("save"))
                .and_then(|save| save.get("insert-final-newline"))
                .is_some()
        });
        let overlay = keymap.map(parse_source).transpose()?.unwrap_or_default();
        let mut config = Self::compose(global, local, Some(overlay))?;
        config.editor.format.on_save = on_save;
        config.editor.files.save.insert_final_newline &= explicit_newline;
        Ok(config)
    }

    fn compose(
        mut global: ConfigRaw,
        local: ConfigRaw,
        overlay: Option<ConfigRaw>,
    ) -> Result<Self, ConfigLoadError> {
        let mut settings =
            settings_from_sources(global.editor, global.terminal, local.editor, local.terminal)?;
        let host = overlay.is_some();
        let overlay = overlay.unwrap_or_default();
        for commands in local.commands.into_iter().chain(overlay.commands) {
            if let Some(global_commands) = &mut global.commands {
                global_commands.merge(commands);
            } else {
                global.commands = Some(commands);
            }
        }
        if let Some(commands) = global.commands {
            settings.editor.commands = commands.into_custom_commands();
        }
        if !host {
            for keys in global.keys.iter().chain(local.keys.iter()) {
                keys.validate_commands(&settings.editor.commands)
                    .map_err(ConfigLoadError::BadConfig)?;
            }
        }
        let (keys, component_keys) = resolve_keymaps(
            global
                .keys
                .into_iter()
                .chain(local.keys)
                .chain(overlay.keys),
        );
        Ok(Config {
            theme: local.theme.or(global.theme),
            keys,
            component_keys,
            editor: settings.editor,
            terminal: settings.terminal,
        })
    }
}
