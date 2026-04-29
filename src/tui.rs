use anyhow::Result;
use crossterm::{
    event::{self, Event, KeyCode, KeyEventKind},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use ratatui::{
    backend::CrosstermBackend,
    layout::{Alignment, Constraint, Direction, Layout, Margin},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph},
    Frame, Terminal,
};
use std::io;

use crate::config::{BackendConfig, Config};

struct Field {
    label: &'static str,
    value: String,
    hint: &'static str,
    masked: bool,
}

impl Field {
    fn new(label: &'static str, value: String, hint: &'static str, masked: bool) -> Self {
        Self { label, value, hint, masked }
    }

    fn display(&self) -> String {
        if self.masked && !self.value.is_empty() {
            if self.value.len() > 8 {
                format!("{}...{}", &self.value[..4], &self.value[self.value.len() - 4..])
            } else {
                "••••••••".to_string()
            }
        } else {
            self.value.clone()
        }
    }
}

pub fn run(initial: Option<Config>) -> Result<Option<Config>> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let config = initial.unwrap_or_default();
    let mut fields = vec![
        Field::new(
            "Backend Base URL",
            config.backend.base_url.clone(),
            "e.g. https://api.openai.com/v1",
            false,
        ),
        Field::new("API Key", config.backend.api_key.clone(), "Your backend API key", true),
        Field::new(
            "Model",
            config.backend.model.clone(),
            "e.g. gpt-4o, deepseek-chat, llama3.2",
            false,
        ),
    ];
    let mut selected = 0usize;
    let mut result = None;

    loop {
        terminal.draw(|f| draw(f, &fields, selected))?;

        if let Event::Key(key) = event::read()? {
            if key.kind != KeyEventKind::Press {
                continue;
            }
            match key.code {
                KeyCode::Esc => break,
                KeyCode::Tab | KeyCode::Down => {
                    selected = (selected + 1) % fields.len();
                }
                KeyCode::BackTab | KeyCode::Up => {
                    selected = if selected == 0 { fields.len() - 1 } else { selected - 1 };
                }
                KeyCode::Enter => {
                    result = Some(Config {
                        backend: BackendConfig {
                            base_url: fields[0].value.trim().to_string(),
                            api_key: fields[1].value.trim().to_string(),
                            model: fields[2].value.trim().to_string(),
                        },
                    });
                    break;
                }
                KeyCode::Backspace => {
                    fields[selected].value.pop();
                }
                KeyCode::Char(c) => {
                    fields[selected].value.push(c);
                }
                _ => {}
            }
        }
    }

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    Ok(result)
}

fn draw(f: &mut Frame, fields: &[Field], selected: usize) {
    let area = f.area();

    let outer = Block::default()
        .title(" startcode — Configure Backend ")
        .title_alignment(Alignment::Center)
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::Cyan));
    f.render_widget(outer, area);

    let inner = area.inner(Margin { horizontal: 3, vertical: 2 });

    let mut constraints: Vec<Constraint> =
        fields.iter().map(|_| Constraint::Length(3)).collect();
    constraints.push(Constraint::Min(1)); // spacer
    constraints.push(Constraint::Length(1)); // help line

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints(constraints)
        .split(inner);

    for (i, field) in fields.iter().enumerate() {
        let is_selected = i == selected;
        let border_style = if is_selected {
            Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(Color::DarkGray)
        };
        let label_style = if is_selected {
            Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(Color::Gray)
        };

        let block = Block::default()
            .title(Span::styled(format!(" {} ", field.label), label_style))
            .borders(Borders::ALL)
            .border_style(border_style);

        let display = field.display();
        let show_cursor = is_selected;
        let text = if display.is_empty() && !show_cursor {
            Paragraph::new(field.hint)
                .block(block)
                .style(Style::default().fg(Color::DarkGray))
        } else {
            let content = if show_cursor {
                format!("{}_", display)
            } else {
                display
            };
            Paragraph::new(content)
                .block(block)
                .style(Style::default().fg(Color::White))
        };
        f.render_widget(text, chunks[i]);
    }

    let help = Paragraph::new(Line::from(vec![
        Span::styled("Tab/↑↓", Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
        Span::raw(" Navigate  "),
        Span::styled("Enter", Style::default().fg(Color::Green).add_modifier(Modifier::BOLD)),
        Span::raw(" Save & Continue  "),
        Span::styled("Esc", Style::default().fg(Color::Red).add_modifier(Modifier::BOLD)),
        Span::raw(" Quit"),
    ]))
    .alignment(Alignment::Center);
    f.render_widget(help, chunks[fields.len() + 1]);
}
